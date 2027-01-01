//! Tests of the suite's own machinery, with no device: a stub side stands in for a GPU, so the
//! transcript, the comparison, the justification rule, the verdicts, the recording's staleness and
//! the report are all checked where there is neither Metal nor Vulkan.

use crate::allowance::{
    accepted_differences, accepted_slug, Allowance, Justification, Loosening, Offered, Unjustified,
};
use crate::case::{
    call, made, Abort, Answer, Case, Failure, Handle, Input, MetalSource, ReRecord, ShaderSource,
    Side, Venue,
};
use crate::compare::compare;
use crate::degradation::{self, Degradation};
use crate::diff::DivergenceKind;
use crate::record::{record, RecordError};
use crate::recording::MACOS_RELEASE;
use crate::recording::{
    Answer as RecordedAnswer, Lookup, Outcome, Provenance, Recording, Validated,
};
use crate::replay::{replay_against, NOTICES_SITE};
use crate::report::Report;
use crate::transcript::{
    ByteLayout, Digest, Element, Gaps, Negative, Node, Observed, Region, Sites, Transcript, Value,
};
use crate::verdict::Verdict;

/// A side that answers from a script rather than from a device, so the suite's own machinery is
/// testable with no GPU.
struct StubSide {
    /// The bytes `read_buffer` answers.
    output: Vec<u8>,
    /// The status `wait` answers.
    status: &'static str,
    /// The notice codes `announced` hands over, once.
    notices: Vec<String>,
    /// The calls that fail, each by its name, with the failure it gives. A list rather than one,
    /// because a case may record a refusal at a site it carries on past **and** stop at a later
    /// call the venue cannot make, and the two together are a shape the verdicts have to get
    /// right.
    refuse: Vec<(&'static str, Failure)>,
    /// The device name the side's venue answers, so a test can hold a venue-scoped ledger row
    /// against one venue and not another.
    device: &'static str,
    /// The macOS release and build the side stands for (`Side::macos_release`): the oracle's,
    /// so record mode's logic runs on any Mac, where a test does not move it (`on_release`).
    /// Record mode holds the device too, so a test that records states the oracle's
    /// (`on(ORACLE_DEVICE)`).
    #[cfg(target_os = "macos")]
    release: (&'static str, &'static str),
    made: u32,
}

impl StubSide {
    fn new(output: Vec<u8>) -> Self {
        Self {
            output,
            status: "Completed",
            notices: Vec::new(),
            refuse: Vec::new(),
            device: "stub",
            #[cfg(target_os = "macos")]
            release: (
                crate::recording::ORACLE_OS_VERSION,
                crate::recording::ORACLE_OS_BUILD,
            ),
            made: 0,
        }
    }

    /// The same side on another macOS release and build.
    #[cfg(target_os = "macos")]
    fn on_release(mut self, version: &'static str, build: &'static str) -> Self {
        self.release = (version, build);
        self
    }

    /// The same side on a venue of another name.
    fn on(mut self, device: &'static str) -> Self {
        self.device = device;
        self
    }

    fn announcing(mut self, codes: &[Degradation]) -> Self {
        self.notices = codes.iter().map(|kind| kind.code().to_owned()).collect();
        self
    }

    fn refusing(mut self, call: &'static str, failure: Failure) -> Self {
        self.refuse.push((call, failure));
        self
    }

    /// The failure the side was told to give at `call`, if any.
    fn refusal(&self, call: &str) -> Option<Failure> {
        self.refuse
            .iter()
            .find(|(named, _)| *named == call)
            .map(|(_, failure)| failure.clone())
    }

    fn handle(&mut self) -> Handle {
        self.made += 1;
        Handle(self.made - 1)
    }
}

impl Side for StubSide {
    fn venue(&self) -> Venue {
        venue_named(self.device)
    }

    #[cfg(target_os = "macos")]
    fn macos_release(&self) -> (String, String) {
        (self.release.0.to_owned(), self.release.1.to_owned())
    }

    fn library(&mut self, _source: &ShaderSource<'_>) -> Answer<Handle> {
        match self.refusal("library") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn compute_pipeline(&mut self, _library: Handle, _entry: &str) -> Answer<Handle> {
        match self.refusal("pipeline") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn buffer(&mut self, _bytes: &[u8]) -> Answer<Handle> {
        Ok(self.handle())
    }

    fn zeroed_buffer(&mut self, _length: usize) -> Answer<Handle> {
        Ok(self.handle())
    }

    fn texture_2d_in_role(
        &mut self,
        _spec: &crate::case::TextureSpec,
        _bytes: &[u8],
    ) -> Answer<Handle> {
        match self.refusal("texture") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn read_texture_over(
        &mut self,
        _texture: Handle,
        size: [u32; 2],
        row_pitch: u32,
        _before: &[u8],
    ) -> Answer<Vec<u8>> {
        let mut bytes = self.output.clone();
        bytes.resize(row_pitch as usize * size[1] as usize, 0);
        Ok(bytes)
    }

    fn dispatch(
        &mut self,
        _pipeline: Handle,
        _bindings: &crate::case::Bindings<'_>,
        _threadgroups: [u32; 3],
        _threads: [u32; 3],
    ) -> Answer<Handle> {
        match self.refusal("dispatch") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn compute_pipeline_with_stage_input(
        &mut self,
        _library: Handle,
        _entry: &str,
        _stage_input: &crate::case::StageInput,
    ) -> Answer<Handle> {
        match self.refusal("pipeline") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn dispatch_threads(
        &mut self,
        _pipeline: Handle,
        _bindings: &crate::case::Bindings<'_>,
        _stage_in: &[crate::case::StageInRegion],
        _grid: [u32; 3],
        _threads: [u32; 3],
    ) -> Answer<Handle> {
        match self.refusal("dispatch") {
            Some(failure) => Err(failure),
            None => Ok(self.handle()),
        }
    }

    fn wait(&mut self, _command_buffer: Handle) -> Answer<Value> {
        Ok(Value::unit_variant(self.status))
    }

    /// A copy-and-fill program, which answers nothing of its own: the refusal a test scripts here
    /// is the interesting half, because a program is where one call stands for a whole list of
    /// steps and a refusal at one of them has to reach the verdict as a refusal.
    fn work(&mut self, _work: &crate::work::Work) -> Answer<crate::work::Done> {
        match self.refusal("work") {
            Some(failure) => Err(failure),
            None => Ok(crate::work::Done::default()),
        }
    }

    fn read_buffer(&mut self, _buffer: Handle, _offset: u64, length: usize) -> Answer<Vec<u8>> {
        let mut bytes = self.output.clone();
        bytes.resize(length, 0);
        Ok(bytes)
    }

    fn announced(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }
}

/// A case over one buffer of 32-bit words, the smallest thing that exercises the whole loop.
struct WordsCase {
    name: &'static str,
    words: u32,
    source: MetalSource,
    allowances: Vec<Allowance>,
    /// The input fingerprint the case states, so a test can make the inputs move.
    input: Vec<u8>,
    /// Whether the output site holds its digest alone, as a case whose probe kept one does.
    digest_only: bool,
    /// The notices the case asserts its work announces ([`Case::asserted_notices`]).
    asserted: Vec<Degradation>,
}

impl WordsCase {
    fn new(name: &'static str, words: u32) -> Self {
        Self {
            name,
            words,
            source: MetalSource::Run,
            allowances: Vec::new(),
            input: vec![0u8; 4],
            digest_only: false,
            asserted: Vec::new(),
        }
    }

    fn layout(&self) -> ByteLayout {
        ByteLayout {
            region: Region::Buffer {
                offset: 0,
                length: u64::from(self.words) * 4,
            },
            element: Element::U32,
            row_offset: 0,
            row_elements: 2,
            row_pitch: 8,
            rows: self.words / 2,
            image_pitch: u32::from(u16::try_from(self.words).unwrap()) * 4,
            images: 1,
            gaps: Gaps::Ignored,
        }
    }

    /// What the output site observed: its bytes, or its digest alone where the case is
    /// digest-only.
    fn observed(&self, output: Vec<u8>) -> Observed {
        if self.digest_only {
            return Observed::absent()
                .digested(crate::transcript::Digest::sha256_prefix16(&output));
        }
        Observed::bytes(output, self.layout())
    }

    /// The transcript the case emits when its run answered `output` and its status was `status`.
    fn transcript(&self, output: Vec<u8>, status: &str, notices: &[&str]) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value("library", Value::ok(Value::Absent));
        sites.value("pipeline", Value::ok(Value::Absent));
        sites.value("buffer/0", Value::ok(Value::Absent));
        sites.value("dispatch", Value::ok(Value::Absent));
        sites.value("status", Value::ok(Value::unit_variant(status)));
        sites.value("read-back", Value::ok(Value::Absent));
        sites.push(Node::leaf("output", self.observed(output)));
        sites.notices(NOTICES_SITE, notices);
        sites.finish()
    }
}

impl Case for WordsCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        self.source.clone()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("buffer:0", &self.input)])
    }

    fn allowances(&self) -> Vec<Allowance> {
        self.allowances.clone()
    }

    fn asserted_notices(&self) -> Vec<Degradation> {
        self.asserted.clone()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let source = ShaderSource {
            bitcode: &[],
            air_text: "",
            entry: "words",
        };
        let library = made(sites, "library", side.library(&source))?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, "words"))?;
        let buffer = made(
            sites,
            "buffer/0",
            side.zeroed_buffer(self.words as usize * 4),
        )?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch(
                pipeline,
                &crate::case::Bindings::buffers(&[buffer]),
                [1, 1, 1],
                [self.words, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(buffer, 0, self.words as usize * 4),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf("output", self.observed(bytes)));
        Ok(())
    }
}

/// A case written for the known-gaps ledger's own tests: one site that a side can be told to
/// refuse **without stopping the case**, and one site whose value can move, so a test can hold a
/// refusal row, a divergence row, or both of one case at once.
///
/// Its own case rather than a real one, on purpose. A test over a real case can only hold the gaps
/// that case happens to have today, so the day the product fixes one the test keeps passing while
/// proving nothing — and the point of the ledger's second direction is that a row cannot outlive
/// its bug. This case owns its inputs and both of its outcomes, so each direction can be broken
/// deliberately and watched to fail.
struct LedgerCase {
    name: &'static str,
}

impl LedgerCase {
    fn new(name: &'static str) -> Self {
        Self { name }
    }

    /// The transcript a side that answered everything, with `output` at the output site, emits:
    /// Metal's answer for this case.
    fn metal(&self, output: u64) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value("library", Value::ok(Value::Absent));
        sites.value("texture", Value::ok(Value::Absent));
        sites.value("pipeline", Value::ok(Value::Absent));
        sites.value("buffer/0", Value::ok(Value::Absent));
        sites.value("dispatch", Value::ok(Value::Absent));
        sites.value("status", Value::ok(Value::unit_variant("Completed")));
        sites.value("read-back", Value::ok(Value::Absent));
        sites.value("output", Value::Uint(output));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }
}

/// The [`LedgerCase`] that asks for no errors.
const ITS_ERRORS_ARE_FAULTS: &str = "ledger-record-failed";

impl Case for LedgerCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// Its texture's refusal is an answer it carries past.
    fn asks_for_errors(&self) -> bool {
        self.name != ITS_ERRORS_ARE_FAULTS
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("buffer:0", &[0u8; 4])])
    }

    fn allowances(&self) -> Vec<Allowance> {
        Vec::new()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let source = ShaderSource {
            bitcode: &[],
            air_text: "",
            entry: "gap",
        };
        let library = made(sites, "library", side.library(&source))?;
        // Recorded and carried past, which is the whole point of the site: a refusal here is one
        // site of the transcript rather than an abort, so one run can hold a refusal and a
        // difference at the same time.
        let _ = call(
            sites,
            "texture",
            side.texture_2d(
                metal2vulkan::metal::PixelFormat::RGBA8Unorm,
                [1, 1],
                4,
                &[0u8; 4],
            ),
            |_| Value::Absent,
        );
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, "gap"))?;
        let buffer = made(sites, "buffer/0", side.zeroed_buffer(4))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch(
                pipeline,
                &crate::case::Bindings::buffers(&[buffer]),
                [1, 1, 1],
                [1, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let bytes = call(sites, "read-back", side.read_buffer(buffer, 0, 4), |_| {
            Value::Absent
        })?;
        let mut word = [0u8; 4];
        word.copy_from_slice(&bytes[..4]);
        sites.value("output", Value::Uint(u64::from(u32::from_le_bytes(word))));
        Ok(())
    }
}

/// A case whose whole work is one [`crate::work::Work`] program, which is the shape a refusal used
/// to disappear in: the program's many steps are one [`Side::work`] call, so a step's refusal
/// reaches the transcript through that one site.
struct ProgramCase {
    name: &'static str,
}

impl ProgramCase {
    fn new(name: &'static str) -> Self {
        Self { name }
    }

    /// The transcript a side that ran the program emits: Metal's answer for this case.
    fn metal(&self) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value("work", Value::ok(Value::Absent));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }
}

impl Case for ProgramCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("calls", b"one program of no steps")])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let program = crate::work::Work::new();
        call(sites, "work", side.work(&program), |_| Value::Absent)?;
        Ok(())
    }
}

/// A refusal at one **step of a program** is [`Verdict::Refused`] at the program's site, and the
/// known-gaps ledger holds a row for it in both directions.
///
/// The gap this closes, which was live until this test: each work interpreter named the step a
/// refusal came from by wrapping a fields value **around** the call's `Err`. The comparison reads a
/// refusal out of one shape alone — Metal answered and we answered `Err` — so what it saw instead
/// was "Metal observed a variant, we observed a fields": a structural divergence. The refusal was
/// therefore invisible to the refused count *and* to the ledger, which covers a refusal by its site
/// and its typed answer and had neither. Two real rows could not be written down because of it.
///
/// Both halves are exercised over fabricated ledgers, as `stale_set_diff` is: with the committed
/// ledger holding no row of this shape, a test that only read a passing run could not reach the
/// second direction at all.
#[test]
fn a_refusal_at_a_step_of_a_program_is_refused_and_the_ledger_holds_it() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, Now, EVERY_VENUE};
    let case = ProgramCase::new("program-step-refusal");
    let recording = recording_of(&case, case.metal(), 3);
    // The failure a work interpreter gives: the runtime's typed error, said to have happened at
    // step 1 of the program, through the one annotation both interpreters share.
    let refused = Failure::named(
        "Error::NotImplemented",
        "the runtime does not implement MultisampledBufferCopy",
    )
    .at_step(1);
    let mut side = StubSide::new(Vec::new()).refusing("work", refused);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "refused", "{}", replayed.verdict);
    assert!(!replayed.verdict.is_compliant());
    let Verdict::Refused { at, .. } = &replayed.verdict else {
        panic!("{}", replayed.verdict);
    };
    let [printed] = at.as_slice() else {
        panic!("{at:?}");
    };
    let (site, answer) = printed.split_once(": ").expect("a site and an answer");
    let (site, answer) = (site.to_owned(), answer.to_owned());
    assert_eq!(site, "case/work");
    // The answer identifies the gap: the typed error the code path gave, and which step of the
    // program gave it. Neither is readable from a kind mismatch.
    assert!(answer.contains("Error::NotImplemented"), "{answer}");
    assert!(answer.contains("MultisampledBufferCopy"), "{answer}");
    assert!(answer.contains("step: 1"), "{answer}");

    // Direction one: a gap nothing has written down fails the run, and the row to add is printed
    // ready to paste rather than reconstructed by hand.
    let rows = vec![replayed];
    let found = against(&rows, &[]);
    let [unlisted @ Expectation::Unlisted { expects, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(*expects, Expects::Refused);
    assert_eq!(unlisted.class(), "no row for this card", "{unlisted}");
    let row = unlisted.row().expect("a row to paste");
    let fields: Vec<&str> = row.split('\t').collect();
    assert_eq!(fields.len(), 6, "{row}");
    assert_eq!(fields[0], "program-step-refusal");
    assert_eq!(fields[2], "refused");
    assert_eq!(fields[3], "case/work");

    // Written down exactly: nothing unexpected, and the run may exit 0 with the gap still printed
    // and still counted as a refusal.
    let listed = vec![KnownGap {
        case: "program-step-refusal".to_owned(),
        venue: EVERY_VENUE.to_owned(),
        expects: Expects::Refused,
        site: site.clone(),
        answer: answer.clone(),
        waiting_on: "the stub refuses the program's second step, which is the point of the stub"
            .to_owned(),
    }];
    assert_eq!(against(&rows, &listed), Vec::new());

    // Direction two, the one that keeps the file from rotting into a silencer: the same row
    // against a run that ran the program fails, and says the row must go.
    let mut ran = StubSide::new(Vec::new());
    let passed = replay_against(&case, &mut ran, &recording).unwrap();
    assert_eq!(passed.verdict.word(), "exact", "{}", passed.verdict);
    let found = against(std::slice::from_ref(&passed), &listed);
    let [gone @ Expectation::NoLongerHeld { gap, now, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(gap.case, "program-step-refusal");
    assert_eq!(*now, Now::Matches);
    let printed = gone.to_string();
    assert!(printed.contains("no longer refuses"), "{printed}");
    assert!(printed.contains("now matches"), "{printed}");
    assert!(printed.contains("drop the row"), "{printed}");

    // A venue that lacks a feature the case needs ran nothing of it, so it says nothing of the row,
    // which names a driver whose other cards have the feature (the RX 550 beside the 7900 XTX).
    let mut lacking = passed.clone();
    lacking.verdict = Verdict::LacksFeature {
        needs: "a feature the venue lacks".to_owned(),
    };
    assert_eq!(against(std::slice::from_ref(&lacking), &listed), Vec::new());

    // And the row's identity is the step as well as the site: the same program refusing at
    // another step is another gap, so the listed row no longer holds and the new one is unlisted.
    let elsewhere = Failure::named(
        "Error::NotImplemented",
        "the runtime does not implement MultisampledBufferCopy",
    )
    .at_step(2);
    let mut other = StubSide::new(Vec::new()).refusing("work", elsewhere);
    let moved = replay_against(&case, &mut other, &recording).unwrap();
    assert_eq!(moved.verdict.word(), "refused");
    let found = against(std::slice::from_ref(&moved), &listed);
    assert_eq!(found.len(), 2, "{found:?}");
    // The new answer is the site's row for this card, differing; the row is held no longer
    // because the site answers otherwise.
    assert!(
        found.iter().any(|why| matches!(
            why,
            Expectation::Unlisted {
                listed: Some((Expects::Refused, was)),
                ..
            } if *was == answer
        ) && why.class() == "row differs"),
        "{found:?}"
    );
    assert!(
        found.iter().any(|why| matches!(
            why,
            Expectation::NoLongerHeld {
                now: Now::Differs,
                ..
            }
        )),
        "{found:?}"
    );
}

/// A case shaped like the families whose answer is one digest per format: it pushes the failing
/// site's node **itself**, and names its own [`Abort`] at a deeper path that says which row of the
/// family failed.
///
/// That is `texture_fills.rs`'s shape, and `chroma_pairs.rs`'s, and `sample_fills.rs`'s: a case
/// whose site is one node but whose rows are many has nothing else to put in the abort. The two
/// paths are therefore different on purpose, which is exactly why the venue's own gap must not be
/// filed under either of them.
struct TwoPathCase {
    name: &'static str,
}

impl TwoPathCase {
    /// The site the case pushes its one node at.
    const SITE: &'static str = "work";
    /// The path the case names in its abort: which row of the family stopped.
    const ROW: &'static str = "work/236/b1";

    fn new(name: &'static str) -> Self {
        Self { name }
    }

    /// Metal's answer: the program ran, and the family's digest stands at its own site.
    fn metal(&self) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value(Self::SITE, Value::ok(Value::Absent));
        sites.leaf(
            "format/236",
            Observed::absent().digested(Digest::sha256_prefix16(b"what Metal filled")),
        );
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }
}

impl Case for TwoPathCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("calls", b"one fill of format 236")])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let program = crate::work::Work::new();
        match side.work(&program) {
            Ok(_) => {
                sites.value(Self::SITE, Value::ok(Value::Absent));
                sites.leaf(
                    "format/236",
                    Observed::absent().digested(Digest::sha256_prefix16(b"what Metal filled")),
                );
                Ok(())
            }
            Err(failure) => {
                sites.push(Node::leaf(Self::SITE, Observed::value(failure.recorded())));
                Err(Abort {
                    at: Self::ROW.to_owned(),
                    failure,
                })
            }
        }
    }
}

/// A **venue's own gap** inside a program is `lacks-feature` even where the case names its abort
/// at a path no site holds, and what the runtime has **not built** still reads `refused` there.
///
/// The gap this closes: [`Failure::lacks`] reached the comparison only through
/// [`Sites::device_gap`](crate::transcript::Sites::device_gap), keyed by a path. Two callers file
/// it as the site is emitted ([`call`] and [`crate::case::probe`]); the third is
/// [`replay_against`], which files it at the path the case's own [`Abort`] names. A case that
/// pushes the node itself and names a deeper row in its abort therefore filed the fact at a site
/// that does not exist, and the refusal read as a gap of **ours** at the site that does.
///
/// Measured on the committed suite, which is what drove this: `texture-fills-236` answers
/// `Unsupported { feature: Format, needs: AnyOf([[Extension(ExtTextureCompressionAstcHdr)]]) }`
/// for `MTLPixelFormatASTC_12x12_HDR`, and the `astc-*-hdr` cases answer the same typed error
/// through [`call`]. One run scored the first `refused` and the second `lacks-feature`: the same
/// device gap, two verdicts, decided by which of two paths a case happened to write. A venue that
/// honestly lacks `VK_EXT_texture_compression_astc_hdr` is not a gap of ours, so the run exited 1
/// for nothing and two ledger rows would have been written for nothing.
///
/// Both directions, because the first alone is vacuous: a reader that answered "the venue lacks
/// it" for every refusal would pass it and launder every unbuilt form in the suite.
#[test]
fn a_venue_gap_inside_a_program_is_the_venues_however_the_case_names_its_abort() {
    use metal2vulkan::device::VkExtension;
    use metal2vulkan::error::{Capability, Error, Feature, Unsupported};
    let case = TwoPathCase::new("two-path-program");
    let recording = recording_of(&case, case.metal(), 3);

    // The venue's own gap: the extension `MTLPixelFormatASTC_12x12_HDR` needs, refused while the
    // program's first resource was made, exactly as a work interpreter hands it over.
    let theirs = Failure::of_translation(&Error::Unsupported(Unsupported::needs(
        Feature::Format,
        Capability::Extension(VkExtension::ExtTextureCompressionAstcHdr),
    )))
    .at_resource(0);
    assert!(
        theirs.lacks.is_some(),
        "the typed refusal names an extension a device could enable"
    );
    let mut side = StubSide::new(Vec::new()).refusing("work", theirs);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(
        replayed.verdict.word(),
        "lacks-feature",
        "{}",
        replayed.verdict
    );
    assert!(replayed.verdict.is_compliant());
    let Verdict::LacksFeature { needs } = &replayed.verdict else {
        panic!("{}", replayed.verdict);
    };
    // The site it names is the one the case pushed, not the row its abort named, and what the
    // venue lacks is readable from it.
    assert!(needs.contains("case/work:"), "{needs}");
    assert!(needs.contains("ExtTextureCompressionAstcHdr"), "{needs}");
    // And a gap of the venue's is not a gap of ours, so the ledger holds nothing against it.
    assert_eq!(
        crate::known_gaps::against(std::slice::from_ref(&replayed), &[]),
        Vec::new()
    );

    // The other direction: the same case, the same two paths, a form the runtime has not built.
    // That is ours to answer for and must still fail.
    let ours = Failure::of_translation(&Error::Unsupported(Unsupported::not_implemented(
        Feature::Format,
    )))
    .at_resource(0);
    assert!(ours.lacks.is_none());
    let mut side = StubSide::new(Vec::new()).refusing("work", ours);
    let refused = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(refused.verdict.word(), "refused", "{}", refused.verdict);
    assert!(!refused.verdict.is_compliant());
    let Verdict::Refused { at, .. } = &refused.verdict else {
        panic!("{}", refused.verdict);
    };
    let [printed] = at.as_slice() else {
        panic!("{at:?}");
    };
    assert!(printed.starts_with("case/work: "), "{printed}");
    assert!(printed.contains("resource: 0"), "{printed}");
    // And the run that made the program is still exact, so neither reading comes from the case
    // being unable to pass at all.
    let mut ran = StubSide::new(Vec::new());
    let passed = replay_against(&case, &mut ran, &recording).unwrap();
    assert_eq!(passed.verdict.word(), "exact", "{}", passed.verdict);
}

/// What the pinned lavapipe lacks is held to the list both ways, and no other venue's is: a change
/// that turns a compared site into one the venue cannot run fails there, and so does a listed site
/// that is compared again.
#[test]
fn a_site_the_pinned_lavapipe_cannot_run_is_held_to_the_list() {
    use crate::lacked_features::{against, listed, Lacking, Surprise};
    use metal2vulkan::device::VkExtension;
    use metal2vulkan::error::{Capability, Error, Feature, Unsupported};
    let case = TwoPathCase::new("two-path-program");
    let recording = recording_of(&case, case.metal(), 3);
    let pin = crate::known_gaps::llvmpipe_pin().unwrap();
    let lavapipe = crate::case::Venue {
        device: format!("llvmpipe ({}, 256 bits)", pin.llvm),
        driver: format!(
            "metal2vulkan-runtime on llvmpipe {} ({})",
            pin.mesa, pin.llvm
        ),
        api: "1.4".to_owned(),
        lossless_compression: false,
        host: None,
    };
    let lacks = Failure::of_translation(&Error::Unsupported(Unsupported::needs(
        Feature::Format,
        Capability::Extension(VkExtension::ExtTextureCompressionAstcHdr),
    )));
    let mut side = StubSide::new(Vec::new()).refusing("work", lacks);
    let mut lacking = replay_against(&case, &mut side, &recording).unwrap();
    let mut ran = StubSide::new(Vec::new());
    let mut passed = replay_against(&case, &mut ran, &recording).unwrap();
    lacking.venue = lavapipe.clone();
    passed.venue = lavapipe.clone();

    let found = against(std::slice::from_ref(&lacking), &[]).unwrap();
    let [Surprise::New(row), ..] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(
        (row.case.as_str(), row.site.as_str()),
        ("two-path-program", "case/work")
    );
    assert!(row.needs.contains("ExtTextureCompressionAstcHdr"), "{row}");
    let rows: Vec<Lacking> = (found.iter())
        .map(|why| match why {
            Surprise::New(row) | Surprise::Gone(row) => row.clone(),
        })
        .collect();
    assert_eq!(
        against(std::slice::from_ref(&lacking), &rows),
        Ok(Vec::new())
    );
    let gone: Vec<Surprise> = rows.iter().cloned().map(Surprise::Gone).collect();
    assert_eq!(against(std::slice::from_ref(&passed), &rows), Ok(gone));

    // Another Mesa, another width, and the same lavapipe without the loop are not held.
    for (from, to) in [
        (pin.mesa.as_str(), "Mesa 1.0.0"),
        ("256 bits", "128 bits"),
        (
            "runtime on",
            "runtime without the attachment feedback loop on",
        ),
    ] {
        let mut other = lacking.clone();
        other.venue.device = lavapipe.device.replace(from, to);
        other.venue.driver = lavapipe.driver.replace(from, to);
        assert_ne!(other.venue, lavapipe, "{from}");
        assert_eq!(against(&[other], &[]), Ok(Vec::new()), "{from}");
    }
    // The committed list reads, and no row of it names a bound of our own.
    let list = listed().unwrap();
    assert!(list
        .iter()
        .all(|row| !row.needs.contains("FunctionStorage")));
}

/// A refusal by a bound we chose is ours: no Vulkan property states the Function storage a thread
/// holds, and past Metal's 32 KiB of threadgroup memory lies the scratch of our own emulation alone.
/// No device lacks either, and the site must not read as the venue's gap.
#[test]
fn a_refusal_by_a_bound_of_our_own_is_no_gap_of_the_venues() {
    use metal2vulkan::device::{VkFeature, VkLimit};
    use metal2vulkan::error::{Capability, Error, Feature, Unsupported};
    let failure = |feature, needed| {
        Failure::of_translation(&Error::Unsupported(Unsupported::needs(feature, needed)))
    };
    let storage = Capability::Limit {
        limit: VkLimit::FunctionStorageBytesPerThread,
        required: 327_680,
        available: 196_608,
    };
    assert_eq!(failure(Feature::PrivateMemory, storage).lacks, None);
    let scratch = Capability::Limit {
        limit: VkLimit::MaxComputeSharedMemorySize,
        required: 32_880,
        available: 32_768,
    };
    assert_eq!(failure(Feature::ThreadgroupMemorySize, scratch).lacks, None);
    let half = Capability::Limit {
        limit: VkLimit::MaxComputeSharedMemorySize,
        required: 32_768,
        available: 16_384,
    };
    assert!(failure(Feature::ThreadgroupMemorySize, half)
        .lacks
        .is_some());
    let lanes = Capability::Limit {
        limit: VkLimit::MaxSubgroupSize,
        required: 32,
        available: 8,
    };
    assert!(failure(Feature::SimdWidth, lanes).lacks.is_some());
    let weights = Capability::Feature(VkFeature::FragmentShaderBarycentric);
    assert!(failure(Feature::Barycentrics, weights).lacks.is_some());
}

/// A failure records as the `Err` the comparison reads a refusal from, however it is annotated.
///
/// The invariant [`Failure`] exists to hold, checked rather than described: every way the suite
/// builds a failure, and the annotation on top of each, records a value
/// [`Value::is_error`](crate::transcript::Value::is_error) answers for. Without it a refusal
/// reaches the comparison as two sides observing different kinds of value, which is a divergence
/// and not a refusal, and the refused count and the ledger both lose it.
#[test]
fn every_failure_records_as_an_error_however_it_is_named() {
    let built = [
        (
            "Error::Translation",
            Failure::of_translation(&metal2vulkan::error::Error::Unsupported(
                metal2vulkan::error::Unsupported::not_implemented(
                    metal2vulkan::error::Feature::Format,
                ),
            )),
        ),
        ("Unavailable", Failure::unavailable("work")),
        (
            "CommandBufferStatus",
            Failure::named("CommandBufferStatus", "the status was not Completed"),
        ),
    ];
    for (variant, failure) in built {
        let plain = failure.recorded();
        assert!(plain.is_error(), "{plain:?}");
        // The annotation names the step and the resource **inside** the error, so the layer the
        // comparison reads stays outermost however many times a failure is named.
        let step = failure.clone().at_step(3).recorded();
        assert!(step.is_error(), "{step:?}");
        let both = failure.at_resource(0).at_step(1).recorded();
        assert!(both.is_error(), "{both:?}");
        // And the typed error is still in what a ledger row would carry, which is what makes the
        // row identify the code path rather than the harness's wrapper.
        let printed = crate::diff::print(&step);
        assert!(printed.contains(variant), "{printed}");
        assert!(printed.contains("step: 3"), "{printed}");
    }
}

/// A case whose two sites are the two shapes a refusal used to vanish in: one whose Metal answer
/// is a **tree of facts**, whose own value is therefore absent, and one whose Metal answer is a
/// bare number.
///
/// Written in the shape the real cases are — a queue's slots, an event's order, a buffer-backed
/// texture's facts and a sparse heap's all record a tree under the site and a typed error at it —
/// so the test holds the pattern those cases use rather than one of its own.
struct FactsCase {
    name: &'static str,
}

impl FactsCase {
    fn new(name: &'static str) -> Self {
        Self { name }
    }

    /// The transcript a side that answered emits: Metal's answer for this case.
    fn metal(&self) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.push(Self::tree());
        sites.value(COUNT, Value::Uint(7));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }

    /// The site whose answer is a tree, with each fact at a distinct value so one taking
    /// another's cannot pass by coincidence. One builder, so neither leg can hold a tree the
    /// other does not.
    fn tree() -> Node {
        Node::branch(FACTS, Vec::new())
            .with(Node::leaf("width", Observed::value(Value::Uint(3))))
            .with(Node::leaf("height", Observed::value(Value::Uint(5))))
    }
}

/// The site whose answer is a tree.
const FACTS: &str = "facts";

/// The site whose answer is a bare number.
const COUNT: &str = "count";

impl Case for FactsCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("facts", b"one tree and one number")])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match side.texture_2d(
            metal2vulkan::metal::PixelFormat::RGBA8Unorm,
            [1, 1],
            4,
            &[0u8; 4],
        ) {
            Ok(_) => {
                sites.push(Self::tree());
                sites.value(COUNT, Value::Uint(7));
            }
            Err(failure) => {
                // The hand-written shape the real cases use: the site carries our typed error, and
                // the run carries on rather than aborting.
                sites.push(Node::leaf(FACTS, Observed::value(failure.recorded())));
                sites.push(Node::leaf(COUNT, Observed::value(failure.recorded())));
            }
        }
        Ok(())
    }
}

/// A refusal is [`Verdict::Refused`] at a site whose Metal answer is a **tree of facts** and at one
/// whose answer is a bare number, and the ledger holds a row for each in both directions.
///
/// Two more shapes the same class of bug reached, found by auditing every path into a verdict after
/// the `Work` program's was fixed, and both are worse than the one that was reported:
///
/// - A **tree**'s own value is [`Value::Absent`](crate::transcript::Value::Absent), and the
///   comparison skips an absent value, so the typed error was dropped outright and the report held
///   one "only Metal observed this site" divergence per child instead. The refusal appeared nowhere
///   at all.
/// - A **bare number** read as two sides observing different kinds of value: a divergence whose
///   answer names neither the typed error nor anything a reader could act on.
///
/// Neither reached the refused count and neither could be written down, which is the same
/// consequence the program step's refusal had.
#[test]
fn a_refusal_where_metals_answer_is_a_tree_or_a_number_is_refused() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, EVERY_VENUE};
    let case = FactsCase::new("facts-refusal");
    let recording = recording_of(&case, case.metal(), 3);
    let mut side = StubSide::new(Vec::new()).refusing(
        "texture",
        Failure::named("Error::Unsupported", "this venue makes no such texture"),
    );
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "refused", "{}", replayed.verdict);
    let Verdict::Refused { at, .. } = &replayed.verdict else {
        panic!("{}", replayed.verdict);
    };
    // Both sites, and **only** the two sites: the tree's children are sites our side never
    // reached, so one divergence each would have buried the refusal that is the fact.
    let sites: Vec<&str> = at
        .iter()
        .map(|printed| printed.split_once(": ").expect("a site").0)
        .collect();
    assert_eq!(sites, vec!["case/facts", "case/count"], "{at:?}");
    let printed = replayed.verdict.to_string();
    assert!(!printed.contains("only Metal observed"), "{printed}");
    assert!(printed.contains("Error::Unsupported"), "{printed}");

    // Direction one: two gaps nothing has written down fail the run.
    let rows = vec![replayed];
    let found = against(&rows, &[]);
    assert_eq!(found.len(), 2, "{found:?}");
    let listed: Vec<KnownGap> = found
        .iter()
        .map(|why| {
            let Expectation::Unlisted {
                case,
                expects,
                site,
                answer,
                ..
            } = why
            else {
                panic!("{why:?}");
            };
            assert_eq!(*expects, Expects::Refused);
            KnownGap {
                case: case.clone(),
                venue: EVERY_VENUE.to_owned(),
                expects: *expects,
                site: site.clone(),
                answer: answer.clone(),
                waiting_on: "the stub makes no texture, which is the point of the stub".to_owned(),
            }
        })
        .collect();
    assert_eq!(against(&rows, &listed), Vec::new());

    // Direction two: against a run that made the texture, both rows read as gaps that look fixed.
    let mut made = StubSide::new(Vec::new());
    let passed = replay_against(&case, &mut made, &recording).unwrap();
    assert_eq!(passed.verdict.word(), "exact", "{}", passed.verdict);
    let found = against(std::slice::from_ref(&passed), &listed);
    assert_eq!(found.len(), 2, "{found:?}");
    for why in &found {
        assert!(matches!(why, Expectation::NoLongerHeld { .. }), "{found:?}");
        assert!(why.to_string().contains("drop the row"), "{why}");
    }
}

/// The words `values` are, as little-endian bytes.
fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A recording of one deterministic answer.
fn recording_of(case: &dyn Case, transcript: Transcript, runs: u32) -> Recording {
    Recording::new(
        case.name(),
        Vec::new(),
        vec![RecordedAnswer {
            key: crate::recording::OracleKey::current(),
            provenance: Provenance::MetalRun,
            device: "the oracle".to_owned(),
            runs,
            outcomes: vec![Outcome { runs, transcript }],
            validated: Validated::Ran,
        }],
    )
}

#[test]
fn an_identical_run_is_exact() {
    let case = WordsCase::new("words", 4);
    let bytes = words(&[1, 2, 3, 4]);
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side = StubSide::new(bytes);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.verdict, Verdict::Exact, "{}", replayed.verdict);
}

#[test]
fn one_word_moving_names_its_row_and_index() {
    let case = WordsCase::new("words", 4);
    let recording = recording_of(
        &case,
        case.transcript(words(&[1, 2, 3, 4]), "Completed", &[]),
        3,
    );
    let mut side = StubSide::new(words(&[1, 2, 9, 4]));
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].path, "case/output");
    let DivergenceKind::Element {
        count,
        largest,
        first,
        ..
    } = &found[0].kind
    else {
        panic!("not an element: {:?}", found[0].kind);
    };
    assert_eq!((first.row, first.index, first.at), (1, 0, 8));
    // One element moved, by 6: the summary is the count and how far, which is what a known-gaps
    // row's answer holds and what makes it stable.
    assert_eq!(*count, 1);
    assert_eq!(*largest, Some(6.0));
    let summary = found[0].kind.to_string();
    assert!(summary.contains("1 element differs"), "{summary}");
    assert!(summary.contains("Metal 3"), "{summary}");
    // The walk position is a line of its own, so it is never part of the row's identity.
    assert!(!summary.contains("row 1"), "{summary}");
    let detail = found[0].kind.detail().unwrap();
    assert!(detail.contains("row 1"), "{detail}");
    // The message names the leaf, not two whole regions, and the report prints both lines.
    let printed = replayed.verdict.to_string();
    assert!(printed.contains("row 1"), "{printed}");
    assert!(printed.contains("Metal 3"), "{printed}");
}

/// Every kind a case can name is a precision note's: `docs/API.md` section 9, the catalogue of
/// the notes the runtime carries, lists its code. The runtime's side announces only the codes of
/// those notes, so a kind outside the catalogue would never be announced, and a case that
/// declared it would hold a claim no run can check.
#[test]
fn every_kind_is_a_catalogued_precision_note() {
    let api = include_str!("../../../docs/API.md");
    let catalogue = api
        .split_once("\n## 9. Degrade notices")
        .and_then(|(_, rest)| rest.split_once("\n## 10."))
        .map(|(section, _)| section)
        .expect("docs/API.md holds sections 9 and 10");
    let missing: Vec<&str> = degradation::ALL
        .iter()
        .map(|kind| kind.code())
        .filter(|code| !catalogue.contains(&format!("\n- `{code}` (precision)")))
        .collect();
    assert!(
        missing.is_empty(),
        "{} kind(s) the catalogue does not list:\n{}",
        missing.len(),
        missing.join("\n")
    );
    // The other way: a note the catalogue lists is a kind a case can name.
    let unnamed: Vec<&str> = (catalogue.lines())
        .filter_map(|line| line.strip_prefix("- `")?.split_once("` (precision)"))
        .map(|(code, _)| code)
        .filter(|&code| !degradation::ALL.iter().any(|kind| kind.code() == code))
        .collect();
    assert!(
        unnamed.is_empty(),
        "{} catalogued note(s) no kind names:\n{}",
        unnamed.len(),
        unnamed.join("\n")
    );
}

#[test]
fn a_notice_we_announce_and_metal_does_not_is_divergent_until_it_is_named() {
    // Not one of the device's native answers, which the suite declares for every case
    // ([`crate::replay::NATIVE_NOTES`]).
    let kind = Degradation::GradFromBias;
    let bytes = words(&[1, 2]);
    let plain = WordsCase::new("words", 2);
    let recording = recording_of(&plain, plain.transcript(bytes.clone(), "Completed", &[]), 3);

    // Unnamed, the notice is a difference nobody is accounting for.
    let mut side = StubSide::new(bytes.clone()).announcing(&[kind]);
    let replayed = replay_against(&plain, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Divergent { .. }),
        "{}",
        replayed.verdict
    );

    // Named, with the notice announced, it is announced rather than divergent.
    let named = WordsCase {
        allowances: vec![crate::replay::notice_allowance(kind.code())],
        ..WordsCase::new("words", 2)
    };
    let mut side = StubSide::new(bytes).announcing(&[kind]);
    let replayed = replay_against(&named, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
}

/// The bytes a lockstep case's output buffer reads back as when no word changed: its 512 bytes
/// of the `0xee` the cases make it with.
fn lockstep_untouched() -> Vec<u8> {
    vec![0xee; 512]
}

/// **The lockstep case declares the SIMD groups' static note.** A device whose answer lacks maximal
/// reconvergence announces `device-reconvergence` for the kernel, as Intel's Windows driver on the
/// UHD 630 does through the rt side; that is the case announced, by that notice. A device with
/// maximal reconvergence announces nothing, and the case is exact.
#[test]
fn the_lockstep_case_declares_the_reconvergence_note() {
    let code = Degradation::DeviceReconvergence.code();
    let mut side =
        StubSide::new(lockstep_untouched()).announcing(&[Degradation::DeviceReconvergence]);
    let verdict = replayed_lockstep(&mut side);
    let Verdict::Announced { fields } = &verdict else {
        panic!("not announced: {verdict}");
    };
    assert!(
        fields.iter().any(|field| field.contains(code)),
        "{fields:?}"
    );
    let mut side = StubSide::new(lockstep_untouched());
    assert_eq!(replayed_lockstep(&mut side), Verdict::Exact);
}

/// **The lockstep case compares no raced word.** The words the race decides are not recorded:
/// whatever they are, the case is exact. What no order changes still compares: a byte the loop does
/// not write, moved, is divergent.
#[test]
fn the_lockstep_case_compares_no_raced_word() {
    let mut raced = lockstep_untouched();
    raced[..256].copy_from_slice(&words(&[7; 64]));
    assert_eq!(replayed_lockstep(&mut StubSide::new(raced)), Verdict::Exact);
    let mut moved = lockstep_untouched();
    moved[256] ^= 1;
    let verdict = replayed_lockstep(&mut StubSide::new(moved));
    assert!(matches!(verdict, Verdict::Divergent { .. }), "{verdict}");
}

/// The lockstep case's verdict against `side`.
fn replayed_lockstep(side: &mut StubSide) -> Verdict {
    let case = crate::cases::simdgroup_lockstep::Lockstep;
    let recording =
        crate::recording::read(case.name()).unwrap_or_else(|why| panic!("{}: {why}", case.name()));
    replay_against(&case, side, &recording).unwrap().verdict
}

/// The suite's central claim, at the one site it is stated: a difference is a bug unless we
/// announced it. A notice declaration is an allowance at `case/notices/*` loosened `Unchecked`,
/// and the notices site holds the whole announced set as one value, so until the subset check
/// beside the walk existed **one declaration unchecked every other notice**. Measured at
/// `f2fc351534`: this case read `announced` with zero divergences while announcing two codes it
/// names nowhere, one of them unrelated to the one it declares.
#[test]
fn a_declared_notice_does_not_excuse_an_undeclared_one() {
    let declared = Degradation::GradFromBias;
    // Neither is one of the device's native answers, which the suite declares for every case
    // ([`crate::replay::NATIVE_NOTES`]). In code order, the order the rows come in.
    let undeclared = [
        Degradation::BicubicFilterArithmetic,
        Degradation::PixelSamplerScaling,
    ];
    let bytes = words(&[1, 2]);
    let case = WordsCase {
        allowances: vec![crate::replay::notice_allowance(declared.code())],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side =
        StubSide::new(bytes.clone()).announcing(&[declared, undeclared[0], undeclared[1]]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    // One row per undeclared code, naming the code, and none for the declared one.
    let named: Vec<&str> = found
        .iter()
        .filter_map(|divergence| match &divergence.kind {
            DivergenceKind::UndeclaredNotice { code } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        named,
        vec![undeclared[0].code(), undeclared[1].code()],
        "{found:?}"
    );
    // A run beside no recording says the same of its notices.
    let alone = crate::compare::undeclared_notices(&replayed.ours, &case.allowances());
    assert_eq!(alone, named);
    // The row says where it was announced and which notice it was, so a reader needs nothing else.
    let printed = replayed.verdict.to_string();
    assert!(printed.contains("case/notices"), "{printed}");
    assert!(
        printed.contains(undeclared[0].code()) && printed.contains(undeclared[1].code()),
        "{printed}"
    );

    // Declaring all three, the same run is announced: the check fires on what is undeclared and
    // on nothing else.
    let whole = WordsCase {
        allowances: [declared, undeclared[0], undeclared[1]]
            .iter()
            .map(|kind| crate::replay::notice_allowance(kind.code()))
            .collect(),
        ..WordsCase::new("words", 2)
    };
    let mut side = StubSide::new(bytes).announcing(&[declared, undeclared[0], undeclared[1]]);
    let replayed = replay_against(&whole, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
}

/// The device's own native answers are declared by the suite for every case: a run that announces
/// one, with every value Metal's, is announced and not divergent, though the case names nothing,
/// and the standing declaration is not counted as the case's own, so the native notes the run did
/// not announce are not reported as allowances that never fired.
#[test]
fn a_native_note_is_declared_for_every_case() {
    let native = Degradation::NativeFma;
    let bytes = words(&[1, 2]);
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side = StubSide::new(bytes).announcing(&[native]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
    assert_eq!(replayed.allowances.named, 0);
    assert_eq!(replayed.allowances.unfired, Vec::new());
}

/// A notice the case asserts its work announces holds a known-gaps row to the note it rests on: a
/// run that announces it, every value Metal's, is announced; the same run without it diverges at
/// the notices site, naming the code, so a row resting on the note cannot cover that run.
#[test]
fn a_run_without_an_asserted_notice_diverges_at_the_notices_site() {
    let asserted = Degradation::DeviceColorConversion;
    let bytes = words(&[1, 2]);
    let case = WordsCase {
        asserted: vec![asserted],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side = StubSide::new(bytes.clone()).announcing(&[asserted]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );

    let mut side = StubSide::new(bytes);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    let missing: Vec<(&str, &str)> = found
        .iter()
        .filter_map(|divergence| match &divergence.kind {
            DivergenceKind::AssertedNoticeMissing { code } => {
                Some((divergence.path.as_str(), code.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        missing,
        vec![("case/notices", asserted.code())],
        "{found:?}"
    );
}

/// The standing declaration is of the notice and of nothing else. A value the device's answer
/// moved is still a divergence, at its own site, where the case names no tolerance; and a notice
/// outside the native set is still the case's to declare, whatever native notes fired beside it.
#[test]
fn a_native_note_declares_no_value_and_excuses_no_other_notice() {
    let native = Degradation::NativeNanEncoding;
    let other = Degradation::GradFromBias;
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(words(&[1, 7])).announcing(&[native, other]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    let undeclared: Vec<&str> = found
        .iter()
        .filter_map(|divergence| match &divergence.kind {
            DivergenceKind::UndeclaredNotice { code } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(undeclared, vec![other.code()], "{found:?}");
    assert!(
        found
            .iter()
            .any(|divergence| divergence.path.starts_with("case/output")),
        "the moved word is a divergence of its own: {found:?}"
    );
    // The notices site itself passes on the native note's declaration: the one notice row is the
    // undeclared code's, with no second row for the set or the counts.
    assert!(
        !found
            .iter()
            .any(|divergence| divergence.path.starts_with("case/notices/")),
        "{found:?}"
    );
}

/// A native note the run did not announce is no loosening the case names: a case that names
/// nothing and announces one other notice reads that notice as undeclared and its notices site as
/// differing, and is not told that it loosens the site with a declaration nothing justified.
#[test]
fn an_unannounced_native_note_is_no_unjustified_loosening() {
    let other = Degradation::GradFromBias;
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(words(&[1, 2])).announcing(&[other]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    assert!(
        found
            .iter()
            .any(|divergence| matches!(divergence.kind, DivergenceKind::UndeclaredNotice { .. })),
        "{found:?}"
    );
    assert!(
        found
            .iter()
            .any(|divergence| divergence.path.starts_with("case/notices/")),
        "the notices site differs as if nothing declared it: {found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|divergence| matches!(divergence.kind, DivergenceKind::Unjustified { .. })),
        "{found:?}"
    );
}

/// The standing set is closed over the native-maths class by construction: every kind whose code
/// says it is the device's native form is in it, so a native note a later change adds cannot be
/// left for every case to declare. Each member is held once.
#[test]
fn the_native_notes_hold_every_native_kind_once() {
    use crate::replay::NATIVE_NOTES;
    for kind in degradation::ALL {
        if kind.code().starts_with("metal2vulkan-degrade-native-") {
            assert!(NATIVE_NOTES.contains(kind), "{kind:?} is missing");
        }
    }
    for (at, kind) in NATIVE_NOTES.iter().enumerate() {
        assert!(!NATIVE_NOTES[..at].contains(kind), "{kind:?} twice");
    }
}

/// No case names a native note, at the notices site or at a value. The suite declares each one
/// for every case, so a case's own declaration states the suite's rule a second time; and a value
/// loosened by one is a tolerance the note's own documentation says validation derives from none.
/// A value the device's native answer moves is a `known-gaps-rt.tsv` row instead, scoped to the
/// venue whose device answers so. The one tolerance that rests on native notes is a bound the
/// specifications state for the operation itself ([`crate::float_columns`]), which names every note
/// that records the operation (`Justification::AnyDegradation`) and is no case's own.
#[test]
fn no_case_names_a_native_note() {
    use crate::replay::NATIVE_NOTES;
    let mut named = Vec::new();
    for case in crate::cases::all() {
        for allowance in case.allowances() {
            let Justification::Degradation(code) = &allowance.justified_by else {
                continue;
            };
            if NATIVE_NOTES.iter().any(|kind| kind.code() == code) {
                named.push(format!(
                    "{} names {code} at {}",
                    case.name(),
                    allowance.path
                ));
            }
        }
    }
    assert!(named.is_empty(), "{}:\n{}", named.len(), named.join("\n"));
}

/// A failing row says which of the device's native notes its own run announced, and names no
/// other notice there: a value the device's native answer moves is a ledger row that names the
/// note recording it, and that note never reads as a difference, so this line is the report's one
/// evidence that it fired in the case the row describes.
#[test]
fn a_failing_row_names_the_native_notes_its_run_announced() {
    let native = Degradation::DeviceTexelConversion;
    assert!(crate::replay::NATIVE_NOTES.contains(&native));
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let render = |side: &mut StubSide| {
        let replayed = replay_against(&case, side, &recording).unwrap();
        assert!(
            matches!(replayed.verdict, Verdict::Divergent { .. }),
            "{}",
            replayed.verdict
        );
        let mut report = Report::new();
        report.add(replayed);
        report.render()
    };
    let line = "the device's native notes this case announced:";
    let noted = render(&mut StubSide::new(words(&[1, 7])).announcing(&[native]));
    assert!(
        noted.contains(&format!("{line} {}", native.code())),
        "{noted}"
    );
    let silent = render(&mut StubSide::new(words(&[1, 7])));
    assert!(!silent.contains(line), "{silent}");
}

/// Every accepted difference a case names is an entry of `docs/API.md` section 10, a venue's
/// answer (`Justification::WithoutCompression`) included. A slug that names no entry justifies
/// nothing on any venue, and a replay says so only where the site it loosens differs: the
/// presented-Mac entry's lead-in was reworded while the compression slug kept the old words, so
/// every site that slug loosens read divergent on the RTX 5080 and on lavapipe, and the M3 Max,
/// whose sites match Metal's, saw nothing.
#[test]
fn every_accepted_difference_a_case_names_is_an_entry() {
    let entries = accepted_differences();
    let mut missing = Vec::new();
    for case in crate::cases::all() {
        for allowance in case.allowances() {
            let slug = match &allowance.justified_by {
                Justification::AcceptedDifference(slug)
                | Justification::WithoutCompression(slug) => slug,
                _ => continue,
            };
            if !entries.contains(slug) {
                missing.push(format!(
                    "{} names {slug} at {}",
                    case.name(),
                    allowance.path
                ));
            }
        }
    }
    missing.dedup();
    assert!(
        missing.is_empty(),
        "{} allowance(s) name no entry of docs/API.md section 10:\n{}",
        missing.len(),
        missing.join("\n")
    );
}

/// Every answer Metal recorded to `heapTextureSizeAndAlignWithDescriptor:` is loosened, both of
/// its numbers, by the entry saying they are the device's own
/// (`texture_query::DEVICE_OWN_SIZES`); the runtime's side holds them to their property
/// instead. An answer the allowances missed would compare the device's numbers with Metal's, which
/// the entry says they are not; one they reach past would excuse a site that is no answer.
#[test]
fn every_recorded_heap_texture_answer_is_held_by_its_property() {
    /// The paths of the `size-and-align` sites under `node` that recorded an answer.
    fn answered(node: &Node, path: &str, out: &mut Vec<String>) {
        let path = match path.is_empty() {
            true => node.name.clone(),
            false => format!("{path}/{}", node.name),
        };
        let ok = matches!(&node.observed.value, Value::Variant { name, .. } if name == "Ok");
        if node.name == "size-and-align" && ok {
            out.push(path.clone());
        }
        for child in &node.children {
            answered(child, &path, out);
        }
    }
    let own = Justification::accepted(crate::texture_query::DEVICE_OWN_SIZES);
    let (mut held, mut missed, mut cases) = (0, Vec::new(), 0);
    for case in crate::cases::all() {
        let Ok(recording) = crate::recording::read(case.name()) else {
            continue;
        };
        let mut paths = Vec::new();
        for outcome in recording.answers.iter().flat_map(|answer| &answer.outcomes) {
            answered(&outcome.transcript.root, "", &mut paths);
        }
        let allowances = case.allowances();
        let loosened = |at: &str| {
            (allowances.iter())
                .any(|allowance| allowance.covers(at) && allowance.justified_by == own)
        };
        cases += usize::from(!paths.is_empty());
        for path in paths {
            for field in ["size", "align"] {
                let at = format!("{path}/Ok/{field}");
                match loosened(&at) {
                    true => held += 1,
                    false => missed.push(format!("{}: {at}", case.name())),
                }
            }
            assert!(
                !loosened(&path),
                "{}: the allowance reaches {path}, where a refusal would be excused",
                case.name()
            );
        }
    }
    assert!(
        missed.is_empty(),
        "{} recorded answer field(s) compared with Metal's on the runtime:\n{}",
        missed.len(),
        missed.join("\n")
    );
    // The heap families' four case kinds over 18 recordings, some two thousand answers: a walk
    // that found none would pass vacuously.
    assert!(cases >= 18 && held >= 2000, "{cases} cases, {held} fields");
}

/// A case that names two notices separately must see **both** fire. A walk that stops at the first
/// covering allowance that holds reads a case declaring two announced notices as "3 named, 2
/// fired, 1 never fired", and its second declaration is dead. A declaration fires on its own code
/// being announced.
#[test]
fn two_notice_declarations_both_fire_when_both_notices_are_announced() {
    let first = Degradation::GradFromBias;
    let second = Degradation::PixelSamplerScaling;
    let bytes = words(&[1, 2]);
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(first.code()),
            crate::replay::notice_allowance(second.code()),
        ],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side = StubSide::new(bytes).announcing(&[first, second]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
    assert_eq!(replayed.allowances.named, 2);
    assert_eq!(
        replayed.allowances.unfired,
        Vec::new(),
        "both declarations are the case's own claims and both notices were announced"
    );
    assert_eq!(replayed.allowances.fired(), 2);
}

/// The other half of keeping that counter load-bearing: a **tolerance** justified by a notice fires
/// only where a value needed it, whatever the notices site did. Announcing the code must not mark a
/// value tolerance used, or a tolerance nothing checked would read as checked.
#[test]
fn a_value_tolerance_does_not_fire_just_because_its_notice_was_announced() {
    let kind = Degradation::GradFromBias;
    let bytes = words(&[1, 2]);
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(kind.code()),
            Allowance::new(
                "case/output",
                Loosening::Unchecked,
                Justification::notice(kind),
            ),
        ],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    // The notice is announced, and every byte matches, so nothing needed the value tolerance.
    let mut side = StubSide::new(bytes).announcing(&[kind]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let unfired: Vec<&str> = replayed
        .allowances
        .unfired
        .iter()
        .map(|unfired| unfired.path.as_str())
        .collect();
    assert_eq!(unfired, vec!["case/output"], "{unfired:?}");
}

/// And the counter the defect was caught by stays load-bearing: a notice-level allowance whose code
/// no run announces still reads as never fired.
#[test]
fn a_notice_declaration_whose_notice_is_quiet_still_reads_as_never_fired() {
    let fired = Degradation::GradFromBias;
    let quiet = Degradation::PixelSamplerScaling;
    let bytes = words(&[1, 2]);
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(fired.code()),
            crate::replay::notice_allowance(quiet.code()),
        ],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut side = StubSide::new(bytes).announcing(&[fired]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.allowances.fired(), 1);
    let unfired = &replayed.allowances.unfired;
    assert_eq!(unfired.len(), 1, "{unfired:?}");
    assert!(
        unfired[0].justified_by.contains(quiet.code()),
        "{unfired:?}"
    );
}

/// `announced_notices` is `announced_at` totalled, so the rule is read in one place: the comparison
/// needs each notice's **site** to say where an undeclared one was announced, and the notice census
/// needs the totals. Worth its own test because blinding that walk fails nothing else in the crate's
/// no-device tests but the undeclared-notice case.
#[test]
fn the_notice_walk_names_its_site_and_totals_its_codes() {
    let mut sites = Sites::new();
    sites.notices(NOTICES_SITE, &["b-code", "a-code", "b-code"]);
    let transcript = sites.finish();
    let announced = transcript.announced_at();
    let seen: Vec<(&str, &str, u64)> = announced
        .iter()
        .map(|at| (at.path.as_str(), at.code.as_str(), at.times))
        .collect();
    assert_eq!(
        seen,
        vec![("case/notices", "a-code", 1), ("case/notices", "b-code", 2)],
        "{announced:?}"
    );
    assert_eq!(
        transcript.announced_notices(),
        [("a-code".to_owned(), 1), ("b-code".to_owned(), 2)]
            .into_iter()
            .collect()
    );
}

/// Two shapes the subset check must not fail, because both are honest. A case may name a code its
/// own run never announced -- a notice is announced once per device per kind -- and that is an
/// unfired declaration, not an undeclared notice. And a case that loosens a *value* by a notice's
/// code has named that code, with the same catalogue and announcement checks applied, so it needs
/// no second allowance saying so again.
#[test]
fn a_notice_named_anywhere_in_the_case_is_declared() {
    let at_the_site = Degradation::GradFromBias;
    let at_a_value = Degradation::PixelSamplerScaling;
    let quiet = Degradation::BicubicFilterArithmetic;
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(at_the_site.code()),
            // Named by a tolerance at a value site, and nowhere else.
            Allowance::new(
                "case/output",
                Loosening::Unchecked,
                Justification::notice(at_a_value),
            ),
            // Named, and not announced by this run: unfired, never a divergence.
            crate::replay::notice_allowance(quiet.code()),
        ],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(words(&[1, 7])).announcing(&[at_the_site, at_a_value]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
    // And the declaration nothing needed is reported as unfired rather than silently kept.
    let unfired: Vec<&str> = replayed
        .allowances
        .unfired
        .iter()
        .map(|unfired| unfired.path.as_str())
        .collect();
    assert_eq!(
        unfired,
        vec![format!("case/{NOTICES_SITE}/*")],
        "{unfired:?}"
    );
}

#[test]
fn an_allowance_whose_notice_did_not_fire_fails_the_case() {
    let kind = Degradation::GradFromBias;
    let case = WordsCase {
        allowances: vec![Allowance::new(
            "case/output",
            Loosening::Unchecked,
            Justification::notice(kind),
        )],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    // The bytes differ and the allowance would cover them, but no notice was announced.
    let mut side = StubSide::new(words(&[1, 7]));
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("not divergent: {}", replayed.verdict);
    };
    let printed = format!("{found:?}");
    assert!(printed.contains("announced no"), "{printed}");
}

/// A notice is announced once per device per kind, so which of a case's notices its own run sees
/// depends on what ran before it. A case that names several therefore has to be justified by any
/// one of them that fired, not by whichever it listed first.
#[test]
fn any_one_of_a_sites_allowances_firing_justifies_the_difference() {
    let fired = Degradation::PixelSamplerScaling;
    let quiet = Degradation::GradFromBias;
    let bytes = words(&[1, 2]);
    let plain = WordsCase::new("words", 2);
    let recording = recording_of(&plain, plain.transcript(bytes.clone(), "Completed", &[]), 3);
    // The quiet kind is listed first, and only the other one was announced.
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(quiet.code()),
            crate::replay::notice_allowance(fired.code()),
        ],
        ..WordsCase::new("words", 2)
    };
    let mut side = StubSide::new(bytes).announcing(&[fired]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
}

/// A row whose Metal answer is a digest, on a device that announced it cannot match it, has to be
/// loosenable: the comparison checks the digest before anything else, so without consulting the
/// case's allowance there a digest-only site could never be loosened at all.
#[test]
fn a_digest_only_site_compares_under_its_allowance() {
    let kind = Degradation::GradFromBias;
    let case = WordsCase {
        allowances: vec![
            Allowance::new(
                "case/output",
                Loosening::Unchecked,
                Justification::notice(kind),
            ),
            crate::replay::notice_allowance(kind.code()),
        ],
        digest_only: true,
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    // Unnamed notice: the digest moving is a divergence.
    let mut side = StubSide::new(words(&[1, 7]));
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Divergent { .. }),
        "{}",
        replayed.verdict
    );
    // With the notice announced, the digest goes unchecked, named and counted.
    let mut side = StubSide::new(words(&[1, 7])).announcing(&[kind]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
}

#[test]
fn an_allowance_naming_no_catalogue_entry_fails_the_case() {
    for justification in [
        Justification::Degradation("metal2vulkan-degrade-no-such-kind".to_owned()),
        Justification::accepted("no-such-accepted-difference"),
    ] {
        let case = WordsCase {
            allowances: vec![Allowance::new(
                "case/output",
                Loosening::Unchecked,
                justification.clone(),
            )],
            ..WordsCase::new("words", 2)
        };
        let bytes = words(&[1, 2]);
        let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
        // Even an exactly matching run fails: the allowance's justification is gone.
        let mut side = StubSide::new(bytes);
        let replayed = replay_against(&case, &mut side, &recording).unwrap();
        assert!(
            matches!(replayed.verdict, Verdict::Divergent { .. }),
            "{justification:?}: {}",
            replayed.verdict
        );
    }
}

#[test]
fn an_accepted_difference_in_the_document_justifies_a_loosened_field() {
    let slug = accepted_differences()
        .first()
        .expect("docs/API.md section 10 holds entries")
        .clone();
    let case = WordsCase {
        allowances: vec![Allowance::new(
            "case/output",
            Loosening::AnyOf(vec![Value::Uint(7)]),
            Justification::accepted(slug),
        )],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(words(&[1, 7]));
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
}

/// A `Between` allowance takes both of its ends and what lies between them, whatever Metal's
/// number is, and nothing past either end; a value that is no number is not between two.
#[test]
fn a_reach_holds_its_ends_and_nothing_past_them() {
    let reach = Allowance::new(
        "case/count",
        Loosening::Between(4.0, 32.0),
        Justification::notice(Degradation::FragmentSimdgroupGrouping),
    );
    let within = |value: Value| reach.within(&Value::Uint(4), &value);
    assert!(within(Value::Uint(4)) && within(Value::Uint(32)) && within(Value::Uint(8)));
    assert!(!within(Value::Uint(3)) && !within(Value::Uint(33)));
    assert!(!within(Value::Bool(true)));
}

/// A `Nonzero` allowance at one element of a byte region (`<site>/<offset>`) takes any nonzero
/// value for the recorded nonzero one there, and nothing else: a zero there, or a moved element
/// beside it, still diverges.
#[test]
fn a_nonzero_allowance_at_an_element_loosens_that_element_alone() {
    let kind = Degradation::GradFromBias;
    let case = WordsCase {
        allowances: vec![
            crate::replay::notice_allowance(kind.code()),
            Allowance::new(
                "case/output/4",
                Loosening::Nonzero,
                Justification::notice(kind),
            ),
        ],
        ..WordsCase::new("words", 2)
    };
    let recording = recording_of(&case, case.transcript(words(&[1, 1]), "Completed", &[]), 3);
    let verdict = |answer: &[u32]| {
        let mut side = StubSide::new(words(answer)).announcing(&[kind]);
        replay_against(&case, &mut side, &recording)
            .unwrap()
            .verdict
    };
    let loosened = verdict(&[1, 16]);
    assert!(matches!(loosened, Verdict::Announced { .. }), "{loosened}");
    for (answer, why) in [
        ([1, 0], "a zero for a nonzero"),
        ([16, 1], "the element beside it"),
    ] {
        let held = verdict(&answer);
        assert!(matches!(held, Verdict::Divergent { .. }), "{why}: {held}");
    }
}

/// Two values of one sRGB code are Metal's answer however far each lies from it, and of two codes
/// are not however near; and the bound at `<site>/<offset>+<stride>` speaks of those elements alone.
#[test]
fn an_srgb_code_is_held_and_not_the_distance() {
    let layout = ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: 32,
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: 8,
        row_pitch: 32,
        rows: 1,
        image_pitch: 32,
        images: 1,
        gaps: Gaps::Ignored,
    };
    // A dark code's linear value: 12.92 of a code's 255th.
    let code = |code: f32| code / 255.0 / 12.92;
    let texels = |red: f32, alpha: f32| {
        let texel = [red, code(5.0), code(5.0), alpha];
        let texels = [texel; 2];
        let bytes = texels.iter().flatten().flat_map(|v| v.to_le_bytes());
        Transcript::new(vec![Node::leaf(
            "texels",
            Observed::bytes(bytes.collect(), layout.clone()),
        )])
    };
    let kind = Degradation::CompressedTexelDecode;
    let allowances = [Allowance::new(
        "case/texels/0+16",
        Loosening::SameSrgbCode,
        Justification::notice(kind),
    )];
    let announced = [kind.code().to_owned()];
    let differs = |metal: (f32, f32), ours: (f32, f32)| {
        let (metal, ours) = (texels(metal.0, metal.1), texels(ours.0, ours.1));
        let found = compare(&metal, &ours, &allowances, Offered::notices(&announced));
        !found.divergences.is_empty()
    };
    let one = (code(9.6), 1.0);
    assert!(
        !differs(one, (code(10.4), 1.0)),
        "one code, 0.8 of it apart"
    );
    assert!(
        differs(one, (code(9.4), 1.0)),
        "two codes, 0.2 of one apart"
    );
    assert!(
        differs(one, (code(9.6), 0.999)),
        "the alpha, which no bound names"
    );
}

#[test]
fn the_accepted_differences_are_read_from_the_document() {
    let entries = accepted_differences();
    assert!(entries.len() > 20, "{} entries", entries.len());
    assert!(entries.contains(&accepted_slug(
        "Two live textures with one ID: a function reads the holder"
    )));
    assert!(!entries.contains(&"nothing-of-the-sort".to_owned()));
}

/// An entry whose bold lead-in wraps onto the next line is an entry. Reading the first line alone
/// made those invisible, so an allowance naming one could never be justified. The first of these
/// wraps in the document today; the second, on one line, is the control.
#[test]
fn an_entry_whose_lead_in_wraps_is_read_whole() {
    let entries = accepted_differences();
    for lead_in in [
        "A draw that reads its own pass's color attachment with no barrier reads, at the pass's \
         first such draw, what the load and the draws before it rendered",
        "Two live textures with one ID: a function reads the holder",
    ] {
        let slug = accepted_slug(lead_in);
        assert!(entries.contains(&slug), "{slug} is not an entry");
    }
}

#[test]
fn a_typed_error_where_metal_answered_is_refused_not_divergent() {
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(Vec::new()).refusing(
        "dispatch",
        Failure::named("Error::Invalid", "the encoder refused the dispatch"),
    );
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Refused {
        at,
        metal_validation,
    } = &replayed.verdict
    else {
        panic!("not refused: {}", replayed.verdict);
    };
    assert_eq!(at.len(), 1, "{at:?}");
    assert!(at[0].starts_with("case/dispatch"), "{at:?}");
    // The recording's validated leg let the case run, so nothing excuses the refusal — and the
    // verdict says which of the three facts that is rather than leaving it to be guessed at.
    assert_eq!(*metal_validation, Validated::Ran.describe());
    let printed = replayed.verdict.to_string();
    assert!(
        printed.contains("plain Metal answered the call"),
        "{printed}"
    );
    assert!(printed.contains("let the case run"), "{printed}");
}

/// A compute stage-in row our side refuses stops at its refusal. The sites the case records after
/// it are Metal's alone, which the comparison folds under the refusal, so the row reads as the
/// refusal and not as a divergence for each leaf of a dispatch that never ran: before the rows
/// stopped there, a refused row's read-back stayed at the filler and every one of its attributes,
/// its thread index and its tail read as divergent (390 sites over the two cases on lavapipe).
#[test]
fn a_refused_stage_in_row_is_its_refusal_alone() {
    let mut replayed_cases = 0;
    for case in crate::cases::all() {
        if !matches!(
            case.name(),
            "attribute-format-fetches" | "stage-in-unread-attributes"
        ) {
            continue;
        }
        let recording = crate::recording::read(case.name()).unwrap();
        // The stub answers every pipeline call by the one name `pipeline`.
        let mut side = StubSide::new(Vec::new()).refusing(
            "pipeline",
            Failure::named(
                "Error::Unsupported",
                "the kernel reads an input the compute encoder does not supply yet: StageIn",
            ),
        );
        let replayed = replay_against(case.as_ref(), &mut side, &recording).unwrap();
        let Verdict::Refused { at, .. } = &replayed.verdict else {
            panic!("{}: not refused alone: {}", case.name(), replayed.verdict);
        };
        // Each refused site is its path and our error.
        let at_pipeline = |refused: &String| {
            (refused.split_once(": ")).is_some_and(|(site, _)| site.ends_with("/pipeline"))
        };
        assert!(
            at.len() > 1 && at.iter().all(at_pipeline),
            "{}: {at:?}",
            case.name()
        );
        replayed_cases += 1;
    }
    assert_eq!(replayed_cases, 2);
}

/// A refusal whose recording never took a validated leg says so, rather than reading as a case
/// Metal's validation let through. The two are different facts and the report must tell them
/// apart: one is a bug of ours, the other is a missing measurement.
#[test]
fn a_refusal_with_no_validated_leg_says_the_fact_is_missing() {
    let case = WordsCase::new("words", 2);
    let mut recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    recording.answers[0].validated = Validated::NotRun;
    let mut side = StubSide::new(Vec::new()).refusing(
        "dispatch",
        Failure::named("Error::Invalid", "the encoder refused the dispatch"),
    );
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Refused {
        metal_validation, ..
    } = &replayed.verdict
    else {
        panic!("not refused: {}", replayed.verdict);
    };
    assert_eq!(*metal_validation, Validated::NotRun.describe());
    assert!(
        metal_validation.contains("never run under it"),
        "{metal_validation}"
    );
    // Never a pass, whatever the validated leg says.
    assert!(!replayed.verdict.is_compliant());
}

#[test]
fn a_venue_that_lacks_the_feature_is_its_own_outcome() {
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut lacking = Failure::named("Error::Unsupported", "no such capability");
    lacking.lacks = Some("the device enables no such capability".to_owned());
    let mut side = StubSide::new(Vec::new()).refusing("pipeline", lacking);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::LacksFeature { .. }),
        "{}",
        replayed.verdict
    );
    // It is neither a pass nor a failure, and it never counts as a divergence.
    assert!(replayed.verdict.is_compliant());
    assert_eq!(replayed.verdict.word(), "lacks-feature");
}

/// A case that records a refusal at a site it **carries on past**, and then stops at a call the
/// venue honestly cannot make.
///
/// This shape had no case in the tree, which is why the hole below went unreached: the only user
/// of [`crate::case::probe`] makes no abortable call after it, and every site that records a
/// failure by hand either runs to the end or aborts at once. So the shape is written here, where
/// it costs no device and cannot be refactored away by a case author.
///
/// `hand_built` chooses how the case says it stopped: through [`made`], which records the venue's
/// gap as it emits the site, or through an `Abort` the case builds itself, which 122 sites in the
/// suite do and which records no such thing. Both have to reach the same verdict.
struct StoppedCase {
    name: &'static str,
    hand_built: bool,
}

impl StoppedCase {
    fn new(name: &'static str, hand_built: bool) -> Self {
        Self { name, hand_built }
    }

    /// The transcript a side that answered everything emits: Metal's answer for this case.
    ///
    /// It holds a site **after** the one that stops our run, so a green verdict here also says
    /// the comparison was told the run stopped: without that, the site Metal alone reached would
    /// be a divergence and no verdict of this case could ever be `lacks-feature`.
    fn metal(&self) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value(SWEPT, Value::ok(Value::Uint(11)));
        sites.value("library", Value::ok(Value::Absent));
        sites.value(STOPS, Value::ok(Value::Absent));
        sites.value("after", Value::Uint(13));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }
}

/// The site the case sweeps over and carries on past.
const SWEPT: &str = "swept";

/// The site the case stops at.
const STOPS: &str = "stops";

impl Case for StoppedCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("calls", b"one sweep and one stop")])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        // A sweep: one refused entry compares as a refusal at its own site and the run goes on.
        crate::case::probe(
            sites,
            SWEPT,
            side.texture_2d(
                metal2vulkan::metal::PixelFormat::RGBA8Unorm,
                [1, 1],
                4,
                &[0u8; 4],
            ),
            |_| Value::Uint(11),
        );
        let source = ShaderSource {
            bitcode: &[],
            air_text: "",
            entry: "stop",
        };
        let library = made(sites, "library", side.library(&source))?;
        if !self.hand_built {
            made(sites, STOPS, side.compute_pipeline(library, "stop"))?;
        } else {
            match side.compute_pipeline(library, "stop") {
                Ok(_) => sites.value(STOPS, Value::ok(Value::Absent)),
                Err(failure) => {
                    sites.push(Node::leaf(STOPS, Observed::value(failure.recorded())));
                    return Err(Abort {
                        at: STOPS.to_owned(),
                        failure,
                    });
                }
            }
        }
        sites.value("after", Value::Uint(13));
        Ok(())
    }
}

/// A case that ends by an [`Abort`] of its own and records no site for the failure still reads as
/// refused, at a site that names where it stopped. It read as announced: a run that stopped is
/// told no difference for the sites it never reached, and nothing else of it said why it stopped.
/// Three cases passed so on a runtime that refused every one of their draws.
#[test]
fn a_run_that_stops_at_no_site_is_refused_all_the_same() {
    /// The case that stops, with the site of its abort left out, or holding other words.
    struct Bare(StoppedCase, Option<Value>);
    impl Case for Bare {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn metal_source(&self) -> MetalSource {
            self.0.metal_source()
        }
        fn inputs(&self) -> Result<Vec<Input>, String> {
            self.0.inputs()
        }
        fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
            let mut all = Sites::new();
            let stopped = self.0.run(side, &mut all);
            let told = all.finish().root.children.into_iter();
            for node in told.filter(|node| stopped.is_ok() || node.name != STOPS) {
                sites.push(node);
            }
            if let (Err(_), Some(words)) = (&stopped, &self.1) {
                sites.value(STOPS, words.clone());
            }
            stopped
        }
    }
    let case = Bare(StoppedCase::new("stopped-at-no-site", true), None);
    let recording = recording_of(&case, case.0.metal(), 3);

    let mut refusing = StubSide::new(Vec::new()).refusing(
        "pipeline",
        Failure::named("Error::Invalid", "the runtime refuses this pipeline"),
    );
    let refused = replay_against(&case, &mut refusing, &recording).unwrap();
    let Verdict::Refused { at, .. } = &refused.verdict else {
        panic!("{}", refused.verdict);
    };
    let [printed] = at.as_slice() else {
        panic!("one site, where the run stopped: {at:?}");
    };
    assert!(printed.starts_with("case/stopped/stops: "), "{printed}");
    assert!(printed.contains("Error::Invalid"), "{printed}");

    // A case that says it at the site in words of its own is refused there alone.
    let words = Value::err(Value::unit_variant("NotMade"));
    let mut refusing = StubSide::new(Vec::new()).refusing(
        "pipeline",
        Failure::named("Error::Invalid", "the runtime refuses this pipeline"),
    );
    let said = Bare(
        StoppedCase::new("stopped-in-its-own-words", true),
        Some(words),
    );
    let refused = replay_against(
        &said,
        &mut refusing,
        &recording_of(&said, said.0.metal(), 3),
    );
    let Verdict::Refused { at, .. } = refused.unwrap().verdict else {
        panic!("refused in the case's own words");
    };
    assert_eq!(at.len(), 1, "{at:?}");
    assert!(at[0].starts_with("case/stops: "), "{at:?}");

    // The venue's own gap stays its own outcome, and is no longer read as announced.
    let mut lacking = Failure::named("Error::Unsupported", "no pipeline of that shape");
    lacking.lacks = Some("the device enables no such capability".to_owned());
    let mut lacks = StubSide::new(Vec::new()).refusing("pipeline", lacking);
    let replayed = replay_against(&case, &mut lacks, &recording).unwrap();
    assert_eq!(
        replayed.verdict.word(),
        "lacks-feature",
        "{}",
        replayed.verdict
    );

    // A run that answers everything holds no such site.
    let mut whole = StubSide::new(Vec::new());
    let replayed = replay_against(&case, &mut whole, &recording).unwrap();
    assert!(replayed.verdict.is_compliant(), "{}", replayed.verdict);
    assert!(!(replayed.ours.root.children.iter()).any(|node| node.name.starts_with("stopped/")));
}

/// A refusal of **ours** at a site the run carried on past outranks the venue's own gap at the
/// site that stopped it, and the ledger can name it.
///
/// The hole this closes, which was the most severe form of a refusal going missing found in this
/// round: `replay` answered `LacksFeature` straight off the abort, **before** comparing anything,
/// so a refusal already recorded at an earlier site vanished behind a verdict that
/// [`Verdict::is_compliant`] answers true for. The run stayed green. `verdict.rs` states the
/// invariant it broke in as many words — "a divergence or a refusal anywhere else in the same case
/// still fails, which is what makes this safe to be compliant" — so this is also the test that
/// catches that claim being false.
///
/// Both ways a case can say it stopped are exercised, because they record different things: the
/// hand-built `Abort` records the typed error and not the fact that the venue is what lacks it,
/// and without `replay` recording that fact at the one place it reads the abort, this case's
/// stopping site would itself read as a refusal of ours.
#[test]
fn a_refusal_before_the_venues_own_gap_outranks_it() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, EVERY_VENUE};
    let lacking = || {
        let mut failure = Failure::named("Error::Unsupported", "no pipeline of that shape");
        failure.lacks = Some("the device enables no such capability".to_owned());
        failure
    };
    for hand_built in [false, true] {
        let case = StoppedCase::new("stopped-after-a-refusal", hand_built);
        let recording = recording_of(&case, case.metal(), 3);

        // Only the venue's gap: the case is its own outcome, as it was before, and the allowances
        // it never reached are not reported as a blind spot.
        let mut lacks = StubSide::new(Vec::new()).refusing("pipeline", lacking());
        let only_lacking = replay_against(&case, &mut lacks, &recording).unwrap();
        assert_eq!(
            only_lacking.verdict.word(),
            "lacks-feature",
            "hand_built {hand_built}: {}",
            only_lacking.verdict
        );
        assert!(only_lacking.verdict.is_compliant());
        assert!(
            only_lacking
                .verdict
                .to_string()
                .contains("no such capability"),
            "{}",
            only_lacking.verdict
        );
        assert_eq!(only_lacking.allowances.unfired, Vec::new());

        // And with a refusal of ours at the site the run carried on past, that refusal is the
        // verdict: non-compliant, named at its own site, and the venue's gap still reported.
        let mut both = StubSide::new(Vec::new())
            .refusing(
                "texture",
                Failure::named("Error::Invalid", "the runtime refuses this texture"),
            )
            .refusing("pipeline", lacking());
        let replayed = replay_against(&case, &mut both, &recording).unwrap();
        assert_eq!(
            replayed.verdict.word(),
            "refused",
            "hand_built {hand_built}: {}",
            replayed.verdict
        );
        assert!(!replayed.verdict.is_compliant());
        let Verdict::Refused { at, .. } = &replayed.verdict else {
            panic!("{}", replayed.verdict);
        };
        let [printed] = at.as_slice() else {
            panic!("the swept site alone, not the stopping one: {at:?}");
        };
        let (site, answer) = printed.split_once(": ").expect("a site and an answer");
        let (site, answer) = (site.to_owned(), answer.to_owned());
        assert_eq!(site, "case/swept");
        assert!(answer.contains("Error::Invalid"), "{answer}");

        // The ledger can name it, which is what being `Refused` buys.
        let rows = vec![replayed];
        let found = against(&rows, &[]);
        let [Expectation::Unlisted { expects, .. }] = found.as_slice() else {
            panic!("{found:?}");
        };
        assert_eq!(*expects, Expects::Refused);
        let listed = vec![KnownGap {
            case: "stopped-after-a-refusal".to_owned(),
            venue: EVERY_VENUE.to_owned(),
            expects: Expects::Refused,
            site: site.clone(),
            answer: answer.clone(),
            waiting_on: "the stub refuses the swept texture, which is the point of the stub"
                .to_owned(),
        }];
        assert_eq!(against(&rows, &listed), Vec::new());
        // A run that stopped at the venue's own gap compared too little to call the row fixed: a
        // venue with the feature does.
        assert_eq!(
            against(std::slice::from_ref(&only_lacking), &listed),
            Vec::new()
        );
    }
}

#[test]
fn inputs_that_are_not_the_recordings_are_unrecorded_never_a_pass() {
    let recorded = WordsCase::new("words", 2);
    let bytes = words(&[1, 2]);
    let recording = recording_of(
        &recorded,
        recorded.transcript(bytes.clone(), "Completed", &[]),
        3,
    );
    let moved = WordsCase {
        input: vec![9u8; 4],
        ..WordsCase::new("words", 2)
    };
    let mut side = StubSide::new(bytes);
    let replayed = replay_against(&moved, &mut side, &recording).unwrap();
    let Verdict::Unrecorded { why } = &replayed.verdict else {
        panic!("not unrecorded: {}", replayed.verdict);
    };
    assert!(why.contains("buffer:0 differs"), "{why}");
    assert!(!replayed.verdict.is_compliant());
}

#[test]
fn a_recording_of_another_oracle_is_stale_and_fails() {
    let case = WordsCase::new("words", 2);
    let mut recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    recording.answers[0].key.os_build = "00A000".to_owned();
    let Err(Lookup::Stale(stale)) = recording.answer() else {
        panic!("a recording of another build is not stale");
    };
    let printed = stale.to_string();
    assert!(printed.contains("ORACLE_OS_BUILD"), "{printed}");

    // And replay refuses it rather than resolving it to a verdict.
    let mut side = StubSide::new(words(&[1, 2]));
    let error = replay_against(&case, &mut side, &recording).unwrap_err();
    assert!(format!("{error}").contains("stale"), "{error}");
}

/// An answer of the oracle whose key names the Metal of another release than the runtime's leaves
/// the case unrecorded at the runtime's release, not stale.
#[test]
fn another_release_s_answer_is_unrecorded_rather_than_stale() {
    let case = WordsCase::new("words", 2);
    let mut recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    recording.answers[0].key.metal_level = "26.0".to_owned();
    assert_eq!(
        recording.answer(),
        Err(Lookup::Unrecorded {
            release: MACOS_RELEASE.to_owned()
        })
    );
}

#[test]
fn a_racy_recording_passes_when_the_run_matches_one_of_its_outcomes() {
    let case = WordsCase::new("words", 2);
    let mut recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 24);
    recording.answers[0].outcomes = vec![
        Outcome {
            runs: 23,
            transcript: case.transcript(words(&[1, 2]), "Completed", &[]),
        },
        Outcome {
            runs: 1,
            transcript: case.transcript(words(&[1, 3]), "Completed", &[]),
        },
    ];
    for seen in [words(&[1, 2]), words(&[1, 3])] {
        let mut side = StubSide::new(seen.clone());
        let replayed = replay_against(&case, &mut side, &recording).unwrap();
        assert_eq!(replayed.verdict, Verdict::Exact, "{seen:?}");
    }
    // A third answer is still a divergence.
    let mut side = StubSide::new(words(&[1, 4]));
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Divergent { .. }),
        "{}",
        replayed.verdict
    );
}

#[test]
fn record_mode_refuses_a_case_that_must_not_be_re_recorded() {
    let case = WordsCase {
        source: MetalSource::Carried {
            from: "a measured table",
            re_record: ReRecord::Forbidden {
                reason: "its Metal leg faults the GPU",
            },
            measured_on: crate::recording::ORACLE_CHIP,
        },
        ..WordsCase::new("words", 2)
    };
    let mut side = StubSide::new(words(&[1, 2]));
    let error = record(&case, &mut side, 1, Validated::NotRun).unwrap_err();
    assert_eq!(
        error,
        RecordError::Forbidden {
            case: "words".to_owned(),
            reason: "its Metal leg faults the GPU".to_owned()
        }
    );
    assert!(format!("{error}").contains("must not be re-recorded"));
}

/// No committed recording holds an `Err` of a case that does not ask for errors: a failure of the
/// case's own Metal leg, which our side can fail alike and pass with nothing read.
#[test]
fn no_recording_holds_a_failure_its_case_did_not_ask_for() {
    let mut held = Vec::new();
    for case in crate::cases::all() {
        let Ok(recording) = crate::recording::read(case.name()) else {
            continue;
        };
        for outcome in recording.answers.iter().flat_map(|answer| &answer.outcomes) {
            if let Err(failed) = crate::record::no_failure(case.as_ref(), &outcome.transcript) {
                held.push(failed.to_string());
            }
        }
    }
    assert!(held.is_empty(), "{held:#?}");
}

/// A row drawn by lot that parts from the answer worked out beside the device is drawn no more on a
/// Mac, whose one GPU also draws its screen: it says where the two part, once, and the rows behind
/// it run. `shrunk` takes the word this gives, so no case draws a row again without it.
#[test]
fn a_row_that_parts_is_drawn_no_more_on_a_mac() {
    let right = || Some(vec![vec![1_u32, 2], vec![3, 40]]);
    for (os, again) in [("macos", false), ("linux", true), ("windows", true)] {
        let (mut side, mut sites) = (StubSide::new(Vec::new()), Sites::new());
        crate::scene::on_side(&mut side, &mut sites, |b| {
            b.row("alike", |b| {
                let alike = right().expect("an answer");
                assert!(b.parted_on(os, &alike, right).is_none());
                assert!(b.parted_on(os, &alike, || None).is_none());
                Ok(())
            });
            for row in ["parts", "behind"] {
                b.row(row, |b| {
                    for _ in 0..2 {
                        let parted = b.parted_on(os, &vec![vec![1, 2], vec![3, 41]], right);
                        assert_eq!(parted.is_some(), again, "{os}");
                    }
                    Ok(())
                });
            }
        });
        let rows = sites.finish().root.children;
        let shown: Vec<_> = (rows.iter())
            .map(|row| (row.name.as_str(), row.children.as_slice()))
            .collect();
        let [("alike", []), ("parts", parts), ("behind", behind)] = shown[..] else {
            panic!("{os}: {rows:?}");
        };
        if again {
            assert!(parts.is_empty() && behind.is_empty(), "{os}: {rows:?}");
            continue;
        }
        for shown in [parts, behind] {
            let [node] = shown else {
                panic!("{os}: {rows:?}");
            };
            let lines = ["behind 3 values", "29]]", "worked out: 28]]"].map(str::to_owned);
            assert_eq!(node.name.as_str(), crate::scene::PARTED);
            assert_eq!(node.observed, Observed::value(Value::Lines(lines.into())));
        }
    }
}

/// The Metal side lets go of a lone row's objects as the row ends. Their handles name the first object of
/// the pool, so a handle is never a later object's and none names nothing.
#[test]
fn a_lone_row_leaves_one_object_of_a_pool() {
    let mut pool: Vec<_> = (0..6).map(std::rc::Rc::new).collect();
    let [before, first, last] = [1, 2, 5].map(|at| std::rc::Rc::downgrade(&pool[at]));
    assert_eq!(crate::scene::leaves_one(&mut pool, 2), 4);
    let held: Vec<i32> = pool.iter().map(|held| **held).collect();
    assert_eq!(held, [0, 1, 0, 0, 0, 0]);
    assert!(before.upgrade().is_some());
    for past in [first, last] {
        assert!(past.upgrade().is_none(), "the pool holds it yet");
    }
    for from in [6, 7] {
        assert_eq!(crate::scene::leaves_one(&mut pool, from), 0);
    }
    // The first row of a case leaves its own first object.
    let mut pool: Vec<_> = (0..3).map(std::rc::Rc::new).collect();
    assert_eq!(crate::scene::leaves_one(&mut pool, 0), 2);
    assert!(pool.iter().all(|held| **held == 0));
    assert_eq!(crate::scene::leaves_one::<i32>(&mut [], 0), 0);
}

/// Metal answers every row drawn by lot as the case works it out: a recording that holds a row's
/// `parted` says that one of the two is wrong, which nobody has looked at.
#[test]
fn no_recording_holds_a_row_that_parts_from_its_worked_out_answer() {
    fn parted(node: &Node) -> bool {
        node.name.as_str() == crate::scene::PARTED || node.children.iter().any(parted)
    }
    let held: Vec<_> = (crate::cases::all().iter())
        .filter_map(|case| crate::recording::read(case.name()).ok())
        .filter(|recording| {
            (recording.answers.iter().flat_map(|answer| &answer.outcomes))
                .any(|outcome| parted(&outcome.transcript.root))
        })
        .map(|recording| recording.case)
        .collect();
    assert!(held.is_empty(), "{held:?}");
}

/// What record mode asks of each run's transcript before it writes one: a failure below another
/// site is found and named, and a case that asks for errors keeps it.
#[test]
fn a_failure_is_an_answer_only_where_the_case_asks_for_one() {
    let transcript = |value| {
        let mut sites = Sites::new();
        let leaf = Node::leaf("program", Observed::value(value));
        sites.push(Node::branch("queue", vec![leaf]));
        sites.finish()
    };
    let failed = transcript(Failure::named("CommandBuffer", "NeverSettled").recorded());
    let asks = LedgerCase::new("ledger-record-asks");
    let asks_for_none = LedgerCase::new(ITS_ERRORS_ARE_FAULTS);
    let refused = crate::record::no_failure(&asks_for_none, &failed).unwrap_err();
    let RecordError::Failed { case, at, failure } = &refused else {
        panic!("{refused}");
    };
    assert_eq!(
        (case.as_str(), at.as_str()),
        (ITS_ERRORS_ARE_FAULTS, "queue/program")
    );
    assert!(failure.contains("NeverSettled"), "{failure}");
    assert!(crate::record::no_failure(&asks, &failed).is_ok());
    let answered = transcript(Value::Bool(true));
    assert!(crate::record::no_failure(&asks_for_none, &answered).is_ok());
}

/// Record mode refuses a case whose **Metal** run stopped, rather than writing a recording of part
/// of it -- and still records the refusal a sweep carries past, which is Metal's answer.
///
/// `crate::case::call` aborts the whole case, so the sites after it are never emitted. Writing that
/// down would be the suite blessing a recording nobody took: on replay, every site past the stop
/// reads as one only our side observed, a divergence the case never asked about, and a recorded
/// Metal `Err` our side happens to match compares **exact** -- the case reporting as passing where
/// neither side did the work. Nothing of that is reachable today, because zero of the committed
/// recordings hold any `Err` at all, which is also why it had to be closed before a case reached
/// it rather than after.
///
/// `LedgerCase` carries both shapes, which is why it is the case here: it makes its library with
/// `made`, which stops the run, and its texture with a `call` whose refusal it carries past. So the
/// two directions are one case with one site moved, not two cases that could drift apart.
#[test]
fn record_mode_refuses_a_case_whose_metal_run_stopped() {
    let case = LedgerCase::new("ledger-record-stopped");
    let refusal = Failure::named("Error::Nil", "newLibraryWithData returned nil");
    // Off macOS there is no Metal to record from, and that check comes first: both legs say so,
    // so the test is honest about what it checked rather than appearing to check more.
    #[cfg(not(target_os = "macos"))]
    {
        let mut stops = StubSide::new(words(&[7])).refusing("library", refusal.clone());
        assert_eq!(
            record(&case, &mut stops, 1, Validated::Ran).unwrap_err(),
            RecordError::NoMetal
        );
    }
    #[cfg(target_os = "macos")]
    {
        // A refusal at the site the case makes with `made`: the run stops, and no recording is
        // written. The site is named, and the refusal in the words a ledger row uses.
        let mut stops = StubSide::new(words(&[7]))
            .on(ORACLE_DEVICE)
            .refusing("library", refusal.clone());
        let error = record(&case, &mut stops, 1, Validated::Ran).unwrap_err();
        let RecordError::Refused {
            case: named,
            at,
            refusal: said,
        } = &error
        else {
            panic!("a stopped Metal run must refuse the recording, not write one: {error:?}");
        };
        assert_eq!(named, case.name());
        assert_eq!(at, "library");
        assert!(said.contains("Error::Nil"), "{said}");
        assert!(
            format!("{error}").contains("would hold part of the case"),
            "{error}"
        );

        // The other direction, so this cannot become a blanket ban on recording a refusal: the
        // same case, the same refusal, at the site it carries past. The transcript is the whole
        // case with one query Metal answered nil for, which is Metal's answer, so it records.
        let mut carries = StubSide::new(words(&[7]))
            .on(ORACLE_DEVICE)
            .refusing("texture", refusal);
        let answer = record(&case, &mut carries, 1, Validated::Ran)
            .expect("a refusal a sweep carries past is Metal's answer, not a truncated run");
        assert_eq!(answer.provenance, Provenance::MetalRun);
        let printed = format!("{:?}", answer.outcomes[0].transcript);
        assert!(
            printed.contains("Error::Nil"),
            "the recording holds the refusal at its own site: {printed}"
        );
        assert!(
            printed.contains("output"),
            "and every site after it, which is what makes it the case's answer: {printed}"
        );
    }
}

#[test]
fn record_mode_counts_the_outcomes_it_saw_with_their_runs() {
    // Off macOS there is no Metal to record from, and record mode says so rather than writing a
    // recording keyed to an oracle that is not here.
    #[cfg(not(target_os = "macos"))]
    {
        let case = WordsCase::new("words", 2);
        let mut side = StubSide::new(words(&[1, 2]));
        assert_eq!(
            record(&case, &mut side, 2, Validated::Ran).unwrap_err(),
            RecordError::NoMetal
        );
    }
    #[cfg(target_os = "macos")]
    {
        let case = WordsCase::new("words", 2);
        let mut side = StubSide::new(words(&[1, 2])).on(ORACLE_DEVICE);
        let answer = record(&case, &mut side, 3, Validated::Ran).unwrap();
        assert_eq!(answer.runs, 3);
        assert_eq!(
            answer.outcomes.len(),
            1,
            "a deterministic case: one outcome"
        );
        assert_eq!(answer.outcomes[0].runs, 3);
        assert_eq!(answer.provenance, Provenance::MetalRun);
    }
}

/// Record mode refuses to take an answer on a Mac that is not the oracle the suite names, naming
/// both, and the host it holds is the side's (`Side::macos_release`): Metal's side reads this
/// host's, and the stub states the oracle's but here, so the record-mode tests above check record
/// mode's logic on any Mac, the CI runner's macOS among them.
#[cfg(target_os = "macos")]
#[test]
fn record_mode_refuses_a_host_that_is_not_the_oracle() {
    use crate::recording::{ORACLE_CHIP, ORACLE_OS_BUILD, ORACLE_OS_VERSION};
    let case = WordsCase::new("words", 2);
    let mut moved = StubSide::new(words(&[1, 2]))
        .on(ORACLE_DEVICE)
        .on_release("26.7.2", "25G332");
    let error = record(&case, &mut moved, 1, Validated::Ran).unwrap_err();
    assert_eq!(
        error,
        RecordError::HostMoved {
            found: format!("{ORACLE_DEVICE} on macOS 26.7.2 (25G332)"),
            named: format!("{ORACLE_CHIP} on macOS {ORACLE_OS_VERSION} ({ORACLE_OS_BUILD})"),
        }
    );
    assert!(
        format!("{error}").contains("re-record every case"),
        "{error}"
    );
    // The oracle's release on another build is moved too: a recording is keyed by both.
    let mut rebuilt = StubSide::new(words(&[1, 2]))
        .on(ORACLE_DEVICE)
        .on_release(ORACLE_OS_VERSION, "26A999");
    assert!(matches!(
        record(&case, &mut rebuilt, 1, Validated::Ran),
        Err(RecordError::HostMoved { .. })
    ));
}

/// The oracle's Metal device as Metal names it (`MTLDevice.name`), the chip the suite names
/// `ORACLE_CHIP`.
const ORACLE_DEVICE: &str = "Apple M3 Max";

/// Record mode refuses a host whose Metal device is not the oracle's chip, on the oracle's macOS
/// release and build as on any other: a virtual machine on that release, whose Metal is a
/// paravirtual device, would otherwise file that device's answers under the oracle's key. The
/// comparison is held directly (`check_oracle`), so this runs on every host, not only on a Mac.
#[test]
fn record_mode_refuses_a_device_that_is_not_the_oracle_chip() {
    use crate::record::check_oracle;
    use crate::recording::{ORACLE_CHIP, ORACLE_OS_BUILD, ORACLE_OS_VERSION};
    let named = format!("{ORACLE_CHIP} on macOS {ORACLE_OS_VERSION} ({ORACLE_OS_BUILD})");
    let paravirtual = "Apple Paravirtual device";
    assert_eq!(
        check_oracle(paravirtual, ORACLE_OS_VERSION, ORACLE_OS_BUILD),
        Err(RecordError::HostMoved {
            found: format!("{paravirtual} on macOS {ORACLE_OS_VERSION} ({ORACLE_OS_BUILD})"),
            named: named.clone(),
        })
    );
    // The oracle's own device on its release and build records; on another build it does not.
    assert_eq!(
        check_oracle(ORACLE_DEVICE, ORACLE_OS_VERSION, ORACLE_OS_BUILD),
        Ok(())
    );
    assert_eq!(
        check_oracle(ORACLE_DEVICE, ORACLE_OS_VERSION, "26A999"),
        Err(RecordError::HostMoved {
            found: format!("{ORACLE_DEVICE} on macOS {ORACLE_OS_VERSION} (26A999)"),
            named,
        })
    );
}

#[test]
fn a_set_diff_prints_what_is_missing_and_what_is_extra() {
    let metal = Transcript::new(vec![Node::leaf(
        "kinds",
        Observed::value(Value::set(["a", "b", "c"])),
    )]);
    let ours = Transcript::new(vec![Node::leaf(
        "kinds",
        Observed::value(Value::set(["b", "c", "d"])),
    )]);
    let found = compare(&metal, &ours, &[], Offered::notices(&[]));
    assert_eq!(found.divergences.len(), 1);
    let printed = found.divergences[0].to_string();
    assert!(printed.contains("2 in both"), "{printed}");
    assert!(printed.contains("missing {\"a\"}"), "{printed}");
    assert!(printed.contains("extra {\"d\"}"), "{printed}");
}

/// A getter's answer our side states is the venue's own limit (`Sites::device_gap`) reads as the
/// venue's gap, `lacks-feature`, and the same answer unstated still diverges.
///
/// The shape is the SIMD blur's on lavapipe: a tile state whose descriptor states no limit answers
/// 960 threads where Metal answers 1024, and the device refused the dispatch of Metal's 32x32
/// threadgroup as its gap (`cases::tile_threadgroups`). Both directions, because a comparison that
/// read every stated site as a gap without looking, or that never read one, would pass one alone.
#[test]
fn a_getter_our_side_states_is_the_devices_limit_is_the_venues_gap() {
    let limit = "max_total_threads_per_threadgroup";
    let facts = |threads: u64| {
        Node::branch("state-facts", Vec::new())
            .with(Node::leaf(limit, Observed::value(Value::Uint(threads))))
    };
    let metal = Transcript::new(vec![facts(1024)]);
    let stated = {
        let mut sites = Sites::new();
        sites.push(facts(960));
        sites.device_gap(
            &format!("state-facts/{limit}"),
            "960 threads of the pipeline, the device's limit: LocalSize",
        );
        sites.finish()
    };
    let found = compare(&metal, &stated, &[], Offered::notices(&[]));
    assert!(found.divergences.is_empty(), "{:?}", found.divergences);
    assert_eq!(found.device_gaps.len(), 1, "{found:?}");
    assert_eq!(
        found.device_gaps[0].path,
        format!("case/state-facts/{limit}")
    );
    let verdict = Verdict::of(&found, &Validated::NotRun);
    assert_eq!(verdict.word(), "lacks-feature", "{verdict}");
    assert!(verdict.is_compliant());
    // A stated site whose answer is Metal's is no gap at all: nothing differed.
    let same = {
        let mut sites = Sites::new();
        sites.push(facts(1024));
        sites.device_gap(&format!("state-facts/{limit}"), "LocalSize");
        sites.finish()
    };
    let found = compare(&metal, &same, &[], Offered::notices(&[]));
    assert!(found.device_gaps.is_empty(), "{found:?}");
    assert_eq!(Verdict::of(&found, &Validated::NotRun).word(), "exact");

    // The other direction: the same answer, not stated, is a divergence of ours.
    let unstated = Transcript::new(vec![facts(960)]);
    let found = compare(&metal, &unstated, &[], Offered::notices(&[]));
    assert!(found.device_gaps.is_empty(), "{found:?}");
    assert_eq!(found.divergences.len(), 1, "{found:?}");
    assert_eq!(Verdict::of(&found, &Validated::NotRun).word(), "divergent");
}

/// **A site name held twice under one parent is reported, on either side, rather than compared by
/// luck.**
///
/// `no_recorded_site_shares_its_name_with_a_sibling` holds the committed recordings to this, which
/// is Metal's half of it. Our side's transcript is built fresh at every replay and is written to no
/// recording, so that test cannot see it at all: a case whose *own* answer repeats a name would
/// have the repeat compared against nothing, with no error and no change of verdict, on every
/// venue forever. So the comparison itself refuses, which covers both sides and every run.
///
/// The repeat Metal holds and the repeat we hold are separate assertions, because they fail for
/// different reasons: the first is a recording nobody should have committed, the second is a case
/// measuring less than it claims right now.
#[test]
fn a_site_name_held_twice_under_one_parent_is_reported_on_either_side() {
    let twins = || {
        Transcript::new(vec![Node::branch(
            "pass",
            vec![
                Node::leaf("buffer", Observed::value(Value::Uint(1))),
                Node::leaf("buffer", Observed::value(Value::Uint(2))),
            ],
        )])
    };
    let single = || {
        Transcript::new(vec![Node::branch(
            "pass",
            vec![Node::leaf("buffer", Observed::value(Value::Uint(1)))],
        )])
    };

    // Neither side repeats: the comparison is of one pair and says nothing about names.
    let clean = compare(&single(), &single(), &[], Offered::notices(&[]));
    assert!(
        clean.divergences.is_empty(),
        "a transcript with no repeat is reported: {:?}",
        clean.divergences
    );

    for (who, metal, ours) in [
        (crate::diff::Side::Ours, single(), twins()),
        (crate::diff::Side::Metal, twins(), single()),
    ] {
        let found = compare(&metal, &ours, &[], Offered::notices(&[]));
        let repeats: Vec<_> = found
            .divergences
            .iter()
            .filter(|held| {
                matches!(
                    held.kind,
                    DivergenceKind::DuplicateSite { held_by, held: 2 } if held_by == who
                )
            })
            .collect();
        assert_eq!(
            repeats.len(),
            1,
            "{who} holding two `buffer` sites is reported {} time(s): {:?}",
            repeats.len(),
            found.divergences
        );
        assert_eq!(repeats[0].path, "case/pass/buffer");
        let printed = repeats[0].to_string();
        assert!(printed.contains("2 sites of this name"), "{printed}");
        // The two sides do not fail the same way, and the difference is why the report has to be
        // on both of them. The sites hold 1 and 2, and Metal's side is what the walk iterates:
        //
        // - the repeat is **ours**, so Metal's one site pairs with our first namesake, matches it,
        //   and our second observation is compared with nothing. Without the report above these
        //   transcripts compare clean while a value nobody read sits in the answer. The loss is
        //   total and silent, and the repeat is the whole of what is reported.
        // - the repeat is **Metal's**, so both its namesakes pair with our one site: one matches
        //   and the other reports a difference against an answer that was never its own. Nothing
        //   is lost, but what is reported is about a pair that does not exist.
        let expected = match who {
            crate::diff::Side::Ours => 1,
            crate::diff::Side::Metal => 2,
        };
        assert_eq!(
            found.divergences.len(),
            expected,
            "the repeat on {who} reported {} divergence(s), not {expected}: {:?}",
            found.divergences.len(),
            found.divergences
        );
    }

    // And no allowance may excuse it: a tolerance names a site by its path, and a path that names
    // two sites names nothing the allowance could be about.
    let loosened = compare(
        &single(),
        &twins(),
        &[Allowance::new(
            "pass/buffer",
            Loosening::Unchecked,
            Justification::accepted(
                accepted_differences()
                    .first()
                    .expect("docs/API.md section 10 holds entries")
                    .clone(),
            ),
        )],
        Offered::notices(&[]),
    );
    assert!(
        loosened
            .divergences
            .iter()
            .any(|held| matches!(held.kind, DivergenceKind::DuplicateSite { .. })),
        "an allowance at the path excused the repeat: {:?}",
        loosened.divergences
    );
}

#[test]
fn an_ordered_list_of_lines_names_the_line_that_moved() {
    let lines = |words: &[&str]| {
        Transcript::new(vec![Node::leaf(
            "printed",
            Observed::value(Value::Lines(words.iter().map(|w| w.to_string()).collect())),
        )])
    };
    let found = compare(
        &lines(&["one", "two", "three"]),
        &lines(&["one", "TWO", "three"]),
        &[],
        Offered::notices(&[]),
    );
    assert_eq!(found.divergences.len(), 1);
    // The summary says how many lines moved and, for one, what the two sides hold. The line's
    // index is a walk position, so it sits in the detail and not in the row's identity.
    let summary = found.divergences[0].kind.to_string();
    assert!(summary.contains("1 line differs"), "{summary}");
    assert!(summary.contains("\"TWO\""), "{summary}");
    assert!(!summary.contains("line 1"), "{summary}");
    let detail = found.divergences[0].kind.detail().unwrap();
    assert!(detail.contains("line 1"), "{detail}");

    // More than one line moving is a count, because the row's job is to say how much: the index
    // of the first is in the detail either way.
    let found = compare(
        &lines(&["one", "two", "three"]),
        &lines(&["ONE", "TWO", "three"]),
        &[],
        Offered::notices(&[]),
    );
    let summary = found.divergences[0].kind.to_string();
    assert_eq!(summary, "2 lines differ");
    assert!(
        found.divergences[0]
            .kind
            .detail()
            .unwrap()
            .contains("line 0"),
        "{:?}",
        found.divergences[0].kind
    );
}

#[test]
fn a_negative_fact_differs_from_a_value_rather_than_from_an_absent_field() {
    let metal = Transcript::new(vec![Node::leaf(
        "blocked",
        Observed::value(Value::Nothing(Negative::DidNotBlock)),
    )]);
    let ours = Transcript::new(vec![Node::leaf("blocked", Observed::value(Value::Uint(3)))]);
    let found = compare(&metal, &ours, &[], Offered::notices(&[]));
    assert_eq!(found.divergences.len(), 1);
    let DivergenceKind::Negative {
        metal,
        ours,
        observed,
    } = &found.divergences[0].kind
    else {
        panic!("{:?}", found.divergences[0]);
    };
    assert_eq!(*metal, Some(Negative::DidNotBlock));
    assert_eq!(*ours, None);
    // The value the other side observed is named, not left as "a value": at the notices site the
    // value IS the whole difference, and a known-gaps row's answer is this printed line.
    assert_eq!(observed.as_deref(), Some("3 (0x3)"));
    let printed = found.divergences[0].kind.to_string();
    assert!(printed.contains("we observed 3 (0x3)"), "{printed}");
}

#[test]
fn the_tree_descends_to_the_leaf_that_moved() {
    let tree = |leaf: Value| {
        Transcript::new(vec![Node::branch(
            "level-0",
            vec![Node::branch(
                "level-1",
                vec![Node::leaf("level-2", Observed::value(leaf))],
            )],
        )])
    };
    let found = compare(
        &tree(Value::Uint(1)),
        &tree(Value::Uint(2)),
        &[],
        Offered::notices(&[]),
    );
    assert_eq!(found.divergences.len(), 1);
    assert_eq!(found.divergences[0].path, "case/level-0/level-1/level-2");
}

#[test]
fn the_gaps_between_rows_compare_where_the_case_asks() {
    let layout = |gaps: Gaps| ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: 8,
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: 2,
        row_pitch: 4,
        rows: 2,
        image_pitch: 8,
        images: 1,
        gaps,
    };
    let bytes = |pad: u8| vec![1, 2, pad, pad, 3, 4, pad, pad];
    for (gaps, divergences) in [(Gaps::Ignored, 0), (Gaps::Compared, 1)] {
        let metal = Transcript::new(vec![Node::leaf(
            "bytes",
            Observed::bytes(bytes(0xaa), layout(gaps)),
        )]);
        let ours = Transcript::new(vec![Node::leaf(
            "bytes",
            Observed::bytes(bytes(0x00), layout(gaps)),
        )]);
        let found = compare(&metal, &ours, &[], Offered::notices(&[]));
        assert_eq!(found.divergences.len(), divergences, "{gaps:?}");
    }
}

/// An allowance in units in the last place reaches a float **inside a byte column**.
///
/// This is the shape every exact-numbers case needs and the one easiest to assume is missing: a
/// case's answer is a buffer of `float`s, not a `Value::Float`, and `Loosening::Ulps` is written
/// against `Value::Float`. The comparison reaches it because it consults the allowance twice --
/// once over the whole `Value::Bytes`, where `Ulps` cannot hold and so falls through, and again
/// per element, where `Element::read` has turned the four bytes into a `Value::Float` of the
/// column's width. So the loosening works, and it works at the right granularity: the element
/// that moved further than the bound is still named.
///
/// The test pins all three facts, because each could regress on its own: one ulp inside a bound of
/// one is announced, two ulps is not, and the bound counts in the column's own width (a `F16`
/// column's ulp is not a `F32` column's).
#[test]
fn an_ulps_allowance_reaches_a_float_inside_a_byte_column() {
    let layout = |element: Element, elements: u32| ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: u64::from(elements * element.size()),
        },
        element,
        row_offset: 0,
        row_elements: elements,
        row_pitch: elements * element.size(),
        rows: 1,
        image_pitch: elements * element.size(),
        images: 1,
        gaps: Gaps::Ignored,
    };
    let site = |bytes: Vec<u8>, element: Element, elements: u32| {
        Transcript::new(vec![Node::leaf(
            "output",
            Observed::bytes(bytes, layout(element, elements)),
        )])
    };
    let words =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
    let allowance = |ulps: u32| {
        vec![Allowance::new(
            "case/output",
            Loosening::Ulps(ulps),
            Justification::Degradation(Degradation::DeviceTranscendentals.code().to_owned()),
        )]
    };
    let announced = [Degradation::DeviceTranscendentals.code().to_owned()];

    // One ulp of a `F32` column, inside a bound of one: announced, nothing divergent.
    let metal = site(words(&[0x3f80_0000, 0x4000_0000]), Element::F32, 2);
    let ours = site(words(&[0x3f80_0001, 0x4000_0000]), Element::F32, 2);
    let found = compare(&metal, &ours, &allowance(1), Offered::notices(&announced));
    assert!(
        found.divergences.is_empty(),
        "one ulp inside a bound of one: {:?}",
        found.divergences
    );
    assert_eq!(found.announced.len(), 1);
    assert_eq!(found.announced[0].path, "case/output");
    assert_eq!(found.announced[0].count, 1);

    // Two ulps against the same bound: the element that moved too far is still named.
    let far = site(words(&[0x3f80_0002, 0x4000_0000]), Element::F32, 2);
    let found = compare(&metal, &far, &allowance(1), Offered::notices(&announced));
    assert_eq!(found.divergences.len(), 1);
    assert_eq!(found.divergences[0].path, "case/output");
    assert!(
        matches!(
            found.divergences[0].kind,
            DivergenceKind::Element {
                element: Element::F32,
                count: 1,
                ..
            }
        ),
        "{:?}",
        found.divergences[0].kind
    );

    // The bound counts in the column's own width: the same two bytes are one ulp apart as a
    // `F16` column and so are announced, where as a `F32` column they are not comparable at all.
    let halves =
        |pair: [u16; 2]| -> Vec<u8> { pair.iter().flat_map(|half| half.to_le_bytes()).collect() };
    let metal_half = site(halves([0x3c00, 0x4000]), Element::F16, 2);
    let ours_half = site(halves([0x3c01, 0x4000]), Element::F16, 2);
    let found = compare(
        &metal_half,
        &ours_half,
        &allowance(1),
        Offered::notices(&announced),
    );
    assert!(
        found.divergences.is_empty(),
        "one ulp of a half column: {:?}",
        found.divergences
    );
}

#[test]
fn a_digest_only_recording_compares_by_its_digest() {
    let digested = |bytes: &[u8]| {
        Transcript::new(vec![Node::leaf(
            "output",
            Observed::absent().digested(Digest::sha256(bytes)),
        )])
    };
    let ours = |bytes: &[u8]| {
        Transcript::new(vec![Node::leaf(
            "output",
            Observed::value(Value::Bytes(bytes.to_vec())).digested(Digest::sha256(bytes)),
        )])
    };
    assert!(compare(
        &digested(b"same"),
        &ours(b"same"),
        &[],
        Offered::notices(&[])
    )
    .is_exact());
    let found = compare(
        &digested(b"same"),
        &ours(b"other"),
        &[],
        Offered::notices(&[]),
    );
    assert!(matches!(
        found.divergences.first().map(|d| &d.kind),
        Some(DivergenceKind::Digest { .. })
    ));
}

/// An answer of nil and an answer that is something differ whichever side gave which, and so does a
/// digest one side alone holds.
#[test]
fn an_absent_answer_differs_from_a_value_and_from_a_digest() {
    let site = |observed: &Observed| Transcript::new(vec![Node::leaf("name", observed.clone())]);
    let kinds = |metal: &Observed, ours: &Observed| -> Vec<DivergenceKind> {
        let found = compare(&site(metal), &site(ours), &[], Offered::notices(&[]));
        (found.divergences.into_iter())
            .map(|divergence| divergence.kind)
            .collect()
    };
    let nil = Observed::absent();
    let value = Observed::value(Value::Uint(3));
    let digest = Observed::absent().digested(Digest::sha256(b"bytes"));
    for one in [&nil, &value, &digest] {
        assert!(kinds(one, one).is_empty(), "{one:?}");
    }
    for (metal, ours) in [(&nil, &value), (&value, &nil)] {
        assert!(
            matches!(kinds(metal, ours)[..], [DivergenceKind::Kind { .. }]),
            "{metal:?} and {ours:?}"
        );
    }
    for (metal, ours) in [
        (&nil, &digest),
        (&digest, &nil),
        (&value, &digest),
        (&digest, &value),
    ] {
        assert!(
            matches!(kinds(metal, ours)[..], [DivergenceKind::Digest { .. }]),
            "{metal:?} and {ours:?}"
        );
    }
}

#[test]
fn the_report_counts_the_verdicts_and_lays_out_the_matrix() {
    let case = WordsCase::new("words", 2);
    let bytes = words(&[1, 2]);
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let mut report = Report::new();
    let mut exact = StubSide::new(bytes);
    report.add_result(replay_against(&case, &mut exact, &recording));
    let mut diverged = StubSide::new(words(&[1, 9]));
    report.add_result(replay_against(&case, &mut diverged, &recording));
    let counts = report.counts();
    assert_eq!(counts.get("exact"), Some(&1));
    assert_eq!(counts.get("divergent"), Some(&1));
    let rendered = report.render();
    assert!(rendered.contains("matrix"), "{rendered}");
    assert!(rendered.contains("words"), "{rendered}");
    assert!(!report.is_compliant());
    assert_eq!(report.failures().len(), 1);
}

/// A venue that lacks a feature passes its row, so the count of such rows is a record of its own:
/// the matrix fails a card whose count rose over its base's, and names the cases that joined.
#[test]
fn the_parts_of_a_selection_hold_each_case_once() {
    use crate::run::{part_named, part_of};
    let alike = |_: &u32| 1;
    let costs = |case: &u32| [1, 1, 9, 1, 1, 4, 1, 4, 1, 1, 1][*case as usize];
    for of in 1..=5 {
        for cost in [&alike as &dyn Fn(&u32) -> u32, &costs] {
            let mut all: Vec<u32> = (1..=of)
                .flat_map(|part| part_of((0..11).collect(), (part, of), cost))
                .collect();
            all.sort_unstable();
            assert_eq!(all, (0..11).collect::<Vec<_>>(), "{of} parts");
        }
    }
    assert_eq!(part_of((0..11).collect(), (2, 3), alike), [1, 4, 7, 10]);
    // 25 in all: 9, 8 and 8.
    let part = |part| part_of((0..11).collect(), (part, 3), costs);
    let parts = [vec![2], vec![0, 3, 5, 6, 9], vec![1, 4, 7, 8, 10]];
    assert_eq!([part(1), part(2), part(3)], parts);
    assert_eq!(part_named("2/4"), Ok((2, 4)));
    for wrong in ["0/4", "5/4", "4", "", "/", "1/0", "a/b", "-1/2"] {
        assert!(part_named(wrong).is_err(), "{wrong}");
    }
}

/// A run of a part that stopped goes on with that part's own cases.
#[test]
fn a_selection_goes_on_from_one_of_its_cases() {
    use crate::run::{from_on, part_of};
    let of_3 = |part| part_of(crate::cases::all(), (part, 3), |case| case.cost());
    let part = || of_3(2);
    let names = |cases: &[Box<dyn Case>]| -> Vec<String> {
        cases.iter().map(|case| case.name().to_owned()).collect()
    };
    let whole = names(&part());
    let rest = from_on(part(), &whole[4]).expect("a case of the part");
    assert_eq!(names(&rest), whole[4..]);
    let other = of_3(1)[0].name().to_owned();
    let why = from_on(part(), &other).err().expect("a case of part 1");
    assert!(why.contains("no case of the selection"), "{why}");
}

#[test]
fn a_replay_records_how_many_cases_the_venue_lacks_a_feature_for() {
    let case = WordsCase::new("words", 2);
    let bytes = words(&[1, 2]);
    let recording = recording_of(&case, case.transcript(bytes.clone(), "Completed", &[]), 3);
    let row = replay_against(&case, &mut StubSide::new(bytes), &recording).expect("a row");
    let mut lacking = row.clone();
    lacking.verdict = Verdict::LacksFeature {
        needs: "a feature the venue lacks".to_owned(),
    };
    let mut report = Report::new();
    report.add_result(Ok(row));
    assert_eq!(
        report.lacking_records(),
        "M2V-MATRIX metric conformance/lacks_feature 0\n"
    );
    report.add_result(Ok(lacking));
    assert!(report.is_compliant());
    assert_eq!(
        report.lacking_records(),
        "M2V-SKIPPED conformance/words a feature the venue lacks\n\
         M2V-MATRIX metric conformance/lacks_feature 1\n"
    );
}

#[test]
fn every_seed_case_states_its_inputs_and_its_metal_source() {
    for case in crate::cases::all() {
        let inputs = case
            .inputs()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        assert!(
            !inputs.is_empty(),
            "{}: a case must prove it fed Metal's inputs",
            case.name()
        );
        // A carried answer says where it came from; a forbidden one says why it must stay carried.
        if let MetalSource::Carried { from, .. } = case.metal_source() {
            assert!(!from.is_empty(), "{}", case.name());
        }
        case.shaders()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
    }
}

/// A carried answer taken on another chip says so in its recording, in a field, and one taken on
/// the oracle says nothing extra.
///
/// Two families here hold an Apple M4's values under a key that names this M3 Max — the machine is
/// gone, so they cannot be re-taken. Before the field existed the fact lived only in the
/// provenance's prose, where no reader and no check could reach it. This test is what keeps the
/// field honest in both directions: a case that starts carrying another chip's values without
/// saying so fails here, and a case that claims another chip while the oracle took its values
/// fails too.
#[test]
fn a_carried_answer_taken_on_another_chip_names_it() {
    use crate::recording::{Provenance, APPLE_M4, ORACLE_CHIP};
    let mut elsewhere = Vec::new();
    for case in crate::cases::all() {
        let claimed = match case.metal_source() {
            MetalSource::Carried { measured_on, .. } => measured_on,
            MetalSource::Run | MetalSource::DidNotReturn { .. } => continue,
        };
        let recorded = crate::recording::read(case.name())
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()))
            .answer()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()))
            .provenance
            .clone();
        let Provenance::Carried { measured_on, .. } = &recorded else {
            panic!("{}: a carried case recorded as {recorded:?}", case.name());
        };
        assert_eq!(measured_on, claimed, "{}", case.name());
        if claimed != ORACLE_CHIP {
            elsewhere.push(case.name());
        }
        assert_eq!(
            recorded.measured_elsewhere(),
            (claimed != ORACLE_CHIP).then_some(claimed),
            "{}",
            case.name()
        );
    }
    // These families, and no others. One the list does not name would mean a table nobody noticed
    // came from another machine. Two families have left it, each because its Metal leg became
    // runnable here: `two_plane_heap_blits`, since nothing it does is Apple SPI, and
    // `ycbcr-minify-band-*`, since the Metal side now lays a texture over a real IOSurface
    // (`metal_surface.rs`). Both record on this chip, and the M4's digests the second carried are
    // kept as its cross-chip check.
    //
    // - `texture-fills-*`: the M4's fill digests, which `fillTexture:` being Apple SPI keeps
    //   carried.
    // - `compute-threadgroup-past-metals-limit`: the M4's answer for a threadgroup past Metal's
    //   1024, which stays carried because this round may not hand a GPU an over-limit
    //   threadgroup to ask again.
    // - `sample-positions-fewer-*`: the M4's coverage for fewer custom sample positions than the
    //   pass's samples, which stays carried because one position **past** the pass's samples is
    //   measured to end Metal's process, so a record run may not walk that family.
    // - `managed-named-*`: an AMD Radeon Pro 5300M's answer for which commit takes a Managed
    //   buffer's named range to its second copy, which the oracle, keeping one copy, cannot give,
    //   and an Intel UHD Graphics 630's of its reader through an address over one copy.
    // - `sample-positions-8x-*`: the 5300M's resolved texels of the sample positions family's pass
    //   at 8 samples, which the oracle, rendering no 8 samples, cannot give.
    // - `tiled-texture-*`: the 5300M's and the UHD 630's answers for a texture of a buffer's tiled
    //   form, whose selector the oracle's buffers do not answer.
    const KNOWN: [&str; 6] = [
        "texture-fills-",
        crate::cases::compute_threadgroups::PAST_METALS_LIMIT,
        "sample-positions-fewer-",
        "managed-named-",
        "sample-positions-8x-",
        "tiled-texture-",
    ];
    for family in KNOWN {
        assert!(
            elsewhere.iter().any(|name| name.starts_with(family)),
            "{family} carries the M4's values: {elsewhere:?}"
        );
    }
    for name in &elsewhere {
        assert!(
            KNOWN.iter().any(|family| name.starts_with(family)),
            "{name} carries another chip's values and is not one of the known families"
        );
    }
    // The file says the chip only where it differs: an oracle-taken recording holds no such field.
    let on_oracle = crate::recording::read(crate::cases::surface_fills::SURFACE_FILLS).unwrap();
    assert_eq!(
        on_oracle.answers[0].provenance.measured_elsewhere(),
        None,
        "a recording taken on the oracle names no other chip"
    );
    assert!(!serde_json::to_string(&on_oracle.answers[0].provenance)
        .unwrap()
        .contains(APPLE_M4));
}

#[test]
fn the_carried_table_of_the_private_type_getters_is_metals_measured_one() {
    let case = crate::cases::indirect_private_types::private_type_getters();
    let transcript = case.measured_transcript().unwrap();
    let answers = |raw: u64, form: &str| {
        let node = transcript
            .root
            .child(&format!("type/{raw}"))
            .unwrap_or_else(|| panic!("no type/{raw}"))
            .child(form)
            .unwrap_or_else(|| panic!("no type/{raw}/{form}"));
        let read = |name: &str| node.child(name).unwrap().observed.value.clone();
        (
            read("command_type"),
            read("answered_primitive_type"),
            read("recorded_primitive_type"),
        )
    };
    let some = |value: u64| Value::Variant {
        name: "Some".to_owned(),
        payload: Box::new(Value::Uint(value)),
    };
    // Types 0 to 6 read back as set; 7, 8 and 9 read back as points.
    assert_eq!(answers(6, "direct"), (Value::Uint(1), some(6), some(6)));
    assert_eq!(answers(7, "direct"), (Value::Uint(1), some(0), some(7)));
    assert_eq!(answers(8, "indexed"), (Value::Uint(2), some(0), some(8)));
    // The command type of an indexed draw of type 9 is none, and its record keeps type 9.
    assert_eq!(answers(9, "indexed"), (Value::Uint(0), some(0), some(9)));
    assert_eq!(answers(9, "direct"), (Value::Uint(1), some(0), some(9)));
}

/// The validated oracle's reader attributes a complaint to the call the marker before it named,
/// strips `NSLog`'s host-specific prefix, and drops the layer's own banner.
#[test]
fn the_validated_leg_reads_metals_own_words() {
    let said = format!(
        "2026-10-23 07:33:40.512 conformance[51249:39389017] {}\n\
         {}rate_map\n\
         2026-10-23 07:33:40.513 conformance[51249:39389017] RasterizationRateMap Layers \
         Validation\n\
         layerCount (0) must be >0 and <=2.\n\
         layers must not be nil.\n",
        "Metal API Validation Enabled",
        crate::validated::MARKER,
    );
    let read = crate::validated::read(&said).expect("a complaint");
    let Validated::Stopped { call, message } = &read else {
        panic!("{read:?}");
    };
    assert_eq!(call, "rate_map");
    // The complaint keeps Metal's words and none of this host's: no process id, no timestamp.
    assert_eq!(
        message,
        "RasterizationRateMap Layers Validation\nlayerCount (0) must be >0 and <=2.\n\
         layers must not be nil."
    );
    assert!(!message.contains("51249"), "{message}");
    // A leg the layer complained about nothing in is not a stop.
    assert_eq!(
        crate::validated::read(&format!(
            "2026-10-23 07:33:40.512 conformance[1:2] Metal API Validation Enabled\n{}rate_map\n",
            crate::validated::MARKER
        )),
        None
    );
}

/// A refusal the recording's validated oracle justifies holds, and the same allowance holds for
/// nothing else: not where the validated leg let the call run, not where it was never taken, and
/// not where Apple's check has moved.
#[test]
fn metals_validation_justifies_a_refusal_and_only_a_recorded_one() {
    let says = "screenSize.width (0) must be >0 and <=32768.";
    let justification = Justification::metal_validation(says);
    let stopped = Validated::Stopped {
        call: "rate_map".to_owned(),
        message: format!("RasterizationRateMap Layers Validation\n{says}"),
    };
    assert_eq!(
        justification.unjustified(&Offered::new(&[], &stopped)),
        None
    );
    assert_eq!(
        justification.unjustified(&Offered::new(&[], &Validated::Ran)),
        Some(Unjustified::MetalValidationRan)
    );
    // The one the whole axis turns on: an unexercised validated leg justifies nothing.
    assert_eq!(
        justification.unjustified(&Offered::notices(&[])),
        Some(Unjustified::MetalValidationNotRun)
    );
    let moved = Validated::Stopped {
        call: "rate_map".to_owned(),
        message: "screenSize.width (0) must be >0 and <=16384.".to_owned(),
    };
    assert!(matches!(
        justification.unjustified(&Offered::new(&[], &moved)),
        Some(Unjustified::MetalValidationSaysOtherwise { .. })
    ));
}

/// A refusal stays a refusal however well documented it is.
///
/// Metal's API validation stopping a call is not Metal refusing it: plain Metal answered, so the
/// row is `Refused` and is not compliant, and the justification buys the words in the report and
/// nothing else. Where the recording holds no such fact, the claim itself fails too.
#[test]
fn a_refusal_reads_by_what_metals_validation_did() {
    let says = "screenSize.width (0) must be >0 and <=32768.";
    let metal = Transcript::new(vec![Node::leaf(
        "map",
        Observed::value(Value::ok(Value::Absent)),
    )]);
    let ours = Transcript::new(vec![Node::leaf(
        "map",
        Observed::value(Value::error("Error::Invalid", Value::Absent)),
    )]);
    let allowances = vec![Allowance::new(
        "case/map",
        Loosening::Unchecked,
        Justification::metal_validation(says),
    )];
    let stopped = Validated::Stopped {
        call: "rate_map".to_owned(),
        message: says.to_owned(),
    };
    let found = crate::compare::compare_run(
        &metal,
        &ours,
        &allowances,
        Offered::new(&[], &stopped),
        true,
    );
    // The refusal is not laundered into an announced difference: it stays its own row.
    assert_eq!(found.refusals.len(), 1, "{found:?}");
    assert!(found.announced.is_empty(), "{found:?}");
    assert!(found.bad_allowances.is_empty(), "{found:?}");
    // What the justification bought: Metal's own words beside the row, and nothing else.
    assert_eq!(
        found.refusals[0].documented_by,
        Some(Justification::metal_validation(says).describe())
    );
    let verdict = Verdict::of(&found, &stopped);
    assert_eq!(verdict.word(), "refused");
    assert!(!verdict.is_compliant(), "a refusal is never compliant");
    let printed = verdict.to_string();
    assert!(printed.contains("documented, not excused"), "{printed}");
    assert!(printed.contains(says), "{printed}");

    // Without the validated leg the claim fails too, so the case says it has no explanation
    // rather than offering one nobody took.
    let found =
        crate::compare::compare_run(&metal, &ours, &allowances, Offered::notices(&[]), true);
    assert_eq!(found.bad_allowances.len(), 1, "{found:?}");
    assert_eq!(
        found.bad_allowances[0].why,
        Unjustified::MetalValidationNotRun
    );
    assert_eq!(found.refusals.len(), 1, "{found:?}");
    assert_eq!(found.refusals[0].documented_by, None);
    // A claim that does not hold fails the case on its own, ahead of the refusal it was made for.
    assert!(!Verdict::of(&found, &Validated::NotRun).is_compliant());
}

/// **A site only Metal reached after a refusal beside it is folded under that refusal.** A row
/// whose rate map we refused never reaches its labels or its later sites, so those are the
/// refusal's and no divergence of their own; a site before the refusal, and a site of another row
/// that refused nothing, still read as only Metal's. So for a refusal only ours holds, where
/// Metal's row recorded the map's facts and no map site: Metal's sites after the last one the
/// rows share before the refusal are the refusal's, and one before that shared site is not.
#[test]
fn a_site_only_metal_reached_after_a_refusal_is_that_refusal_s() {
    let uint = |word: u64| Observed::value(Value::Uint(word));
    let refused = || {
        Observed::value(Value::error(
            "Error::Unavailable",
            Value::Lines(vec!["rate_map".to_owned()]),
        ))
    };
    let metal = Transcript::new(vec![
        Node::branch(
            "refused-then-more",
            vec![
                Node::leaf("map", uint(1)),
                Node::branch("labelled", vec![Node::leaf("0-0", uint(2))]),
                Node::leaf("after", uint(3)),
            ],
        ),
        Node::branch(
            "missing-before",
            vec![Node::leaf("first", uint(4)), Node::leaf("map", uint(5))],
        ),
        Node::branch("refused-nothing", vec![Node::leaf("x", uint(6))]),
        Node::branch(
            "refused-only-ours",
            vec![
                Node::leaf("facts", uint(7)),
                Node::leaf("coordinates", uint(8)),
            ],
        ),
        Node::branch(
            "refused-after-shared",
            vec![
                Node::leaf("early", uint(9)),
                Node::leaf("shared", uint(10)),
                Node::leaf("facts", uint(11)),
            ],
        ),
    ]);
    let ours = Transcript::new(vec![
        Node::branch(
            "refused-then-more",
            vec![
                Node::leaf("map", refused()),
                Node::branch("labelled", Vec::new()),
            ],
        ),
        Node::branch("missing-before", vec![Node::leaf("map", refused())]),
        Node::branch("refused-nothing", Vec::new()),
        Node::branch("refused-only-ours", vec![Node::leaf("map", refused())]),
        Node::branch(
            "refused-after-shared",
            vec![Node::leaf("shared", uint(10)), Node::leaf("map", refused())],
        ),
    ]);
    let found = compare(&metal, &ours, &[], Offered::notices(&[]));
    let divergences: Vec<&str> = found
        .divergences
        .iter()
        .map(|at| at.path.as_str())
        .collect();
    assert_eq!(
        divergences,
        [
            "case/missing-before/first",
            "case/refused-nothing/x",
            "case/refused-after-shared/early"
        ],
        "{found:?}"
    );
    let refusals: Vec<&str> = found.refusals.iter().map(|at| at.path.as_str()).collect();
    assert_eq!(
        refusals,
        [
            "case/refused-then-more/map",
            "case/missing-before/map",
            "case/refused-only-ours/map",
            "case/refused-after-shared/map"
        ],
        "{found:?}"
    );
}

/// **A tracked write behind busy work is read whole or not at all.** Metal recorded 0 words behind
/// one busy command buffer and behind three, and every word with nothing ahead of the writer. The
/// runtime answers either behind any, by whether the busy work still held the writer as the reader
/// was committed: both are Metal's answers and neither is a divergence. A count between them, a
/// copy that ran beside the fill, is one.
#[test]
fn a_tracked_write_behind_busy_work_is_read_whole_or_not_at_all() {
    use crate::cases::fence_orders::{TRACKED, TRACKED_BEHIND_BUSY, TRACKED_BEHIND_ONE};
    use crate::event_orders::Status;
    use crate::fence_orders::{FenceOrder, WORDS};
    let answer = |words| {
        let order = FenceOrder {
            waiter_completed_before_the_release: None,
            updater_before_the_release: None,
            source_words_when_the_waiter_completed: None,
            copied_words: Some(words),
            updater_at_the_end: Status::read("Completed"),
            waiter_at_the_end: Status::read("Completed"),
        };
        Transcript::new(vec![order.node("order")])
    };
    // The paths that diverge where Metal recorded `metal` words and ours reads `ours`.
    let paths = |name: &str, metal: u64, ours: u64| -> Vec<String> {
        let case = crate::cases::named(name).expect("a fence case");
        let rt = Offered::notices(&[]);
        let found = compare(&answer(metal), &answer(ours), &case.allowances(), rt);
        assert!(found.bad_allowances.is_empty(), "{name}: {found:?}");
        found.divergences.iter().map(|at| at.path.clone()).collect()
    };
    let words = ["case/order/y/words-written"];
    for name in [TRACKED_BEHIND_ONE, TRACKED_BEHIND_BUSY] {
        for ours in [0, WORDS] {
            assert_eq!(paths(name, 0, ours), [""; 0], "{name}: {ours} words");
        }
        for ours in [1, WORDS / 2, WORDS - 1] {
            assert_eq!(paths(name, 0, ours), words, "{name}: {ours} words");
        }
    }
    // With nothing ahead of the writer, every word and no other count.
    assert_eq!(paths(TRACKED, WORDS, WORDS), [""; 0]);
    assert_eq!(paths(TRACKED, WORDS, 0), words);
}

/// **The running-signal case's `MTLEvent` reading may be `Committed`, and its `MTLSharedEvent`
/// reading `Scheduled`.** The case names the accepted difference that the runtime schedules a
/// command buffer once its submit thread is free ([`Justification::AcceptedDifference`]): a
/// waiting command buffer still `Committed` with no handler run, where Metal had scheduled it, is
/// no divergence, nor is either row's signalling command buffer still `Committed` when the waiting
/// one was read. It names the one that the runtime schedules a shared event's waiter as it is
/// submitted: such a waiter `Scheduled` with its handler run, where Metal held it at `Committed`,
/// is none either. A status other than the two is a row.
#[test]
fn a_wait_met_by_a_running_signal_may_read_committed() {
    let case = (crate::cases::event_orders::all().into_iter())
        .find(|case| case.name() == crate::cases::event_orders::WAIT_BEHIND_A_RUNNING_SIGNAL)
        .expect("the running-signal case");
    let allowances = case.allowances();
    let row = |name: &str, status: &str, handlers: Value, signaller: &str| {
        Node::branch(
            name,
            vec![
                Node::leaf(
                    "waiting/status-while-the-signaller-runs",
                    Observed::value(Value::unit_variant(status)),
                ),
                Node::leaf(
                    "waiting/handlers-while-the-signaller-runs",
                    Observed::value(handlers),
                ),
                Node::leaf(
                    "signalling/status-when-the-waiting-one-was-read",
                    Observed::value(Value::unit_variant(signaller)),
                ),
            ],
        )
    };
    let scheduled = || Value::Lines(vec!["scheduled".to_owned()]);
    let none = || Value::Nothing(Negative::RanNothing);
    let transcript = |event: (&str, Value, &str), shared: (&str, Value, &str)| {
        Transcript::new(vec![
            row("order/event", event.0, event.1, event.2),
            row("order/shared-event", shared.0, shared.1, shared.2),
        ])
    };
    let metal = transcript(
        ("Scheduled", scheduled(), "Scheduled"),
        ("Committed", none(), "Scheduled"),
    );
    // Both signallers not yet reached by the submit thread when the waiting ones were read.
    let ours = transcript(
        ("Committed", none(), "Committed"),
        ("Committed", none(), "Committed"),
    );
    // The divergences' paths, sorted: the handlers' site ahead of the status's.
    let paths = |found: &crate::compare::Comparison| -> Vec<String> {
        let mut paths: Vec<String> = found.divergences.iter().map(|at| at.path.clone()).collect();
        paths.sort();
        paths
    };
    let event_sites = [
        "case/order/event/waiting/handlers-while-the-signaller-runs",
        "case/order/event/waiting/status-while-the-signaller-runs",
    ];
    let rt = Offered::notices(&[]);
    let found = compare(&metal, &ours, &allowances, rt);
    assert!(found.divergences.is_empty(), "{found:?}");
    assert!(found.bad_allowances.is_empty(), "{found:?}");

    // The shared event's waiter scheduled as it was submitted, its handler run.
    let shared = transcript(
        ("Scheduled", scheduled(), "Scheduled"),
        ("Scheduled", scheduled(), "Scheduled"),
    );
    let found = compare(&metal, &shared, &allowances, rt);
    assert!(found.divergences.is_empty(), "{found:?}");
    assert!(found.bad_allowances.is_empty(), "{found:?}");
    // Its status other than the two is a row.
    let completed = transcript(
        ("Scheduled", scheduled(), "Scheduled"),
        ("Completed", scheduled(), "Scheduled"),
    );
    let found = compare(&metal, &completed, &allowances, rt);
    assert_eq!(
        paths(&found),
        ["case/order/shared-event/waiting/status-while-the-signaller-runs"],
        "{found:?}"
    );

    // Nor is a status other than `Committed` or `Scheduled`, the waiting one's or a signaller's.
    let completed = transcript(
        ("Completed", scheduled(), "Scheduled"),
        ("Committed", none(), "Scheduled"),
    );
    let found = compare(&metal, &completed, &allowances, rt);
    assert_eq!(paths(&found), event_sites[1..], "{found:?}");
    let ended = transcript(
        ("Scheduled", scheduled(), "Completed"),
        ("Committed", none(), "Completed"),
    );
    let found = compare(&metal, &ended, &allowances, rt);
    assert_eq!(
        paths(&found),
        [
            "case/order/event/signalling/status-when-the-waiting-one-was-read",
            "case/order/shared-event/signalling/status-when-the-waiting-one-was-read"
        ],
        "{found:?}"
    );

    // A slug `docs/API.md` does not hold fails the case.
    let unknown = vec![Allowance::new(
        "case/order/event/*",
        Loosening::Unchecked,
        Justification::accepted("no-such-entry"),
    )];
    let found = compare(&metal, &ours, &unknown, rt);
    assert_eq!(found.bad_allowances.len(), 1, "{found:?}");
    assert!(!Verdict::of(&found, &Validated::NotRun).is_compliant());
}

/// **A venue's own answer at a site that differs on a venue presenting Metal's compression is the
/// site's one row.** [`crate::replay::without_compression`] holds only where the venue keeps no
/// texture compressed; on the Mac that recorded the case (MoltenVK on the M3 Max) it holds
/// nowhere, and the site then compares as if the case loosened nothing. A difference there is the
/// site's own divergence, or its own refusal, and the declaration adds no second row at its own
/// path, which no ledger row keyed by the site could hold. On a venue keeping no compression the
/// same difference is announced, and any other answer is a divergence.
#[test]
fn a_venues_own_answer_on_a_compressing_venue_leaves_the_site_its_one_row() {
    let leaf = |value: Value| Transcript::new(vec![Node::leaf("blit", Observed::value(value))]);
    let metal = leaf(Value::Uint(0x7fc0_0000));
    let kept = Value::Uint(0x7fc0_0001);
    let allowances = vec![crate::replay::without_compression("blit", kept.clone())];
    let ours = leaf(kept);
    let compressing = Offered::new(&[], &Validated::NotRun);
    let found = crate::compare::compare(&metal, &ours, &allowances, compressing);
    assert!(found.bad_allowances.is_empty(), "{found:?}");
    let verdict = Verdict::of(&found, &Validated::NotRun);
    let Verdict::Divergent {
        found: diverged, ..
    } = &verdict
    else {
        panic!("the site differs on a compressing venue: {verdict}");
    };
    let paths: Vec<&str> = diverged.iter().map(|at| at.path.as_str()).collect();
    assert_eq!(paths, ["case/blit"], "{verdict}");
    // Nothing checked the claim here, and the report says why.
    assert_eq!(found.unfired.len(), 1, "{found:?}");
    assert_eq!(
        found.unfired[0].why,
        Some(Unjustified::VenueCompresses.to_string())
    );

    let refused = leaf(Value::error("Error::Invalid", Value::Absent));
    let metal_answered = leaf(Value::ok(Value::Absent));
    let found =
        crate::compare::compare_run(&metal_answered, &refused, &allowances, compressing, true);
    assert!(found.bad_allowances.is_empty(), "{found:?}");
    assert_eq!(found.refusals.len(), 1, "{found:?}");
    assert_eq!(found.refusals[0].documented_by, None);

    let found = crate::compare::compare(&metal, &ours, &allowances, compressing.on_venue(false));
    assert!(found.divergences.is_empty(), "{found:?}");
    assert!(found.bad_allowances.is_empty(), "{found:?}");
    assert_eq!(found.announced.len(), 1, "{found:?}");
    assert_eq!(found.announced[0].path, "case/blit");

    // A third answer there is neither Metal's nor the declared one.
    let other = leaf(Value::Uint(0x7fc0_0002));
    let found = crate::compare::compare(&metal, &other, &allowances, compressing.on_venue(false));
    assert_eq!(found.divergences.len(), 1, "{found:?}");
    assert_eq!(found.divergences[0].path, "case/blit");
}

/// A refusal nothing documents is still exactly one refusal, and the words say plain Metal
/// answered.
#[test]
fn an_undocumented_refusal_is_one_row_and_names_no_excuse() {
    let metal = Transcript::new(vec![Node::leaf(
        "map",
        Observed::value(Value::ok(Value::Absent)),
    )]);
    let ours = Transcript::new(vec![Node::leaf(
        "map",
        Observed::value(Value::error("Error::Invalid", Value::Absent)),
    )]);
    let found =
        crate::compare::compare_run(&metal, &ours, &[], Offered::new(&[], &Validated::Ran), true);
    assert_eq!(found.refusals.len(), 1, "{found:?}");
    assert_eq!(found.refusals[0].documented_by, None);
    let verdict = Verdict::of(&found, &Validated::Ran);
    assert_eq!(verdict.word(), "refused");
    assert!(!verdict.is_compliant());
    let printed = verdict.to_string();
    assert!(
        printed.contains("plain Metal answered the call"),
        "{printed}"
    );
    assert!(!printed.contains("documented"), "{printed}");
}

/// The rate-map cases state the descriptor they feed and loosen nothing.
#[test]
fn the_rate_map_cases_name_what_justifies_them() {
    let cases = crate::cases::rate_maps::all();
    let names: Vec<&str> = cases.iter().map(|case| case.name()).collect();
    assert_eq!(
        names,
        vec![
            crate::cases::rate_maps::NO_LAYERS,
            crate::cases::rate_maps::ZERO_SCREEN_WIDTH
        ]
    );
    for case in &cases {
        // Record mode runs both on Metal: neither can fault the GPU, because neither reaches it.
        assert_eq!(case.metal_source(), MetalSource::Run);
        assert!(case.metal_source().forbidden().is_none());
        // Every case states its own inputs, and the descriptor is what it feeds.
        let inputs = case.inputs().unwrap();
        assert!(
            inputs.iter().any(|input| input.name == "descriptor"),
            "{inputs:?}"
        );
        // Every answer compares exactly: neither case loosens anything, and neither rests on the
        // validated oracle (the zero-screen-width refusal that did is closed).
        assert!(case.allowances().is_empty(), "{}", case.name());
    }
}

/// The committed recordings hold the second Metal oracle, and hold all three of its answers.
///
/// This ties the recordings to the cases: a re-record that lost the validated leg, or an Apple
/// release whose wording moved, fails here with no device and no Metal, instead of surfacing as a
/// puzzling verdict later. It is also the standing proof that the axis has been exercised — the
/// thing the suite could not say before these cases existed.
#[test]
fn the_committed_recordings_carry_all_three_validated_answers() {
    let validated = |case: &str| {
        crate::recording::read(case)
            .unwrap_or_else(|why| panic!("{case}: {why}"))
            .answer()
            .unwrap_or_else(|why| panic!("{case}: {why}"))
            .validated
            .clone()
    };
    let says = |case: &str, words: &str| match validated(case) {
        Validated::Stopped { call, message } => {
            assert_eq!(call, "rate_map", "{case}");
            assert!(message.contains(words), "{case}: {message}");
        }
        other => panic!("{case}: {other:?}"),
    };
    // Stopped: Metal's own API validation refuses what plain Metal answered, in its own words.
    says(
        crate::cases::rate_maps::NO_LAYERS,
        crate::cases::rate_maps::NO_LAYERS_SAYS,
    );
    says(
        crate::cases::rate_maps::ZERO_SCREEN_WIDTH,
        crate::cases::rate_maps::ZERO_WIDTH_SAYS,
    );
    // Ran: the layer had nothing to say about a compute case, and the plain answer stood.
    for case in crate::cases::pass_bytes::all() {
        assert_eq!(validated(case.name()), Validated::Ran, "{}", case.name());
    }
    // NotRun: a carried answer was never run here at all, and the file says so rather than
    // implying Metal's validation was content with it.
    assert_eq!(
        validated(crate::cases::indirect_private_types::PRIVATE_TYPE_GETTERS),
        Validated::NotRun
    );
}

/// **No committed recording holds an address Metal printed.**
///
/// A validation complaint names the object it is about by its pointer
/// (`<AGXG15XFamilyBuffer: 0x7b81438e00>`), which is this run's heap and moves under ASLR, so a
/// recording that kept one could never be re-recorded byte for byte — and a re-record that changes
/// nothing is how a fingerprint refresh is told from a re-measurement. `crate::validated::read`
/// normalises them to `0xADDR`; this is what keeps "contained to six recordings" from quietly
/// becoming sixty, in this family or any other.
///
/// Every answer of every recording is read, not only the newest chip's, so an answer carried from
/// another chip cannot smuggle one in.
#[test]
fn no_recorded_message_holds_an_address() {
    /// `0x` and this many hexadecimal digits is an address, which is
    /// `crate::validated::ADDRESS_DIGITS`.
    const DIGITS: usize = 6;
    let holds_address = |text: &str| {
        let bytes = text.as_bytes();
        (0..bytes.len()).any(|at| {
            bytes[at] == b'0'
                && at + 1 < bytes.len()
                && bytes[at + 1] | 0x20 == b'x'
                && bytes[at + 2..]
                    .iter()
                    .take_while(|byte| byte.is_ascii_hexdigit())
                    .count()
                    >= DIGITS
        })
    };
    // The scan itself finds one, so a green run means the recordings are clean and not that the
    // check cannot fire.
    assert!(holds_address("<AGXG15XFamilyBuffer: 0x7b81438e00>"));
    assert!(!holds_address("length = 8, mask = 0xffff"));
    let mut held: Vec<String> = Vec::new();
    let mut messages = 0;
    for case in crate::cases::all() {
        let recording = crate::recording::read(case.name())
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        for answer in &recording.answers {
            let Validated::Stopped { call, message } = &answer.validated else {
                continue;
            };
            messages += 1;
            if holds_address(message) {
                held.push(format!("{}: {call}: {message}", case.name()));
            }
        }
    }
    assert!(
        held.is_empty(),
        "{} recording(s) keep an address Metal printed, which no re-record can reproduce:\n{}",
        held.len(),
        held.join("\n")
    );
    // And the walk really read the validated messages there are, so the emptiness above is a
    // result rather than a selection that found nothing to look at.
    assert!(messages > 0, "no recording holds a validation complaint");
}

/// **No site of a committed recording shares its name with a sibling.**
///
/// A path is how the comparison finds the answer to hold a site's answer against, so two children
/// of one node under one name is a pair the walk cannot settle. It does not fail loudly: it pairs
/// a site with whichever namesake it reaches, reports a difference of shape between two things
/// that were never the same observation, and never compares what the case was asking about. That
/// is what it did -- a case of this round named the call that made its buffer and the buffer's
/// bytes after the pass both `buffer`, and its first whole-case replay reported six cases
/// divergent at `case/buffer`, with Metal's bytes against our `Ok` of the make, having compared no
/// byte of either.
///
/// So the invariant is held here rather than left to each case's author, over every answer of
/// every recording: a name is unique among its siblings. It was measured before it was written,
/// across all 706 recordings, and those six sites were the only duplicates in the suite.
#[test]
fn no_recorded_site_shares_its_name_with_a_sibling() {
    fn duplicates(path: &str, node: &crate::transcript::Node, found: &mut Vec<String>) {
        let here = match path.is_empty() {
            true => node.name.to_string(),
            false => format!("{path}/{}", node.name),
        };
        // The same reading of the rule the comparison uses, so the two cannot drift: a recording
        // this accepts is one `compare` will not report a duplicate at, and the other way about.
        for (name, held) in node.repeated_children() {
            found.push(format!("{here}: {held} children named {name}"));
        }
        for child in &node.children {
            duplicates(&here, child, found);
        }
    }
    // The walk finds one where there is one, so a green run means the recordings are clean rather
    // than that the check cannot fire.
    let twins = Node::branch(
        "case",
        vec![
            Node::leaf("buffer", Observed::absent()),
            Node::leaf("buffer", Observed::absent()),
        ],
    );
    let mut control = Vec::new();
    duplicates("", &twins, &mut control);
    assert_eq!(
        control.len(),
        1,
        "the walk does not see a duplicate: {control:?}"
    );
    let mut found = Vec::new();
    let mut sites = 0;
    for case in crate::cases::all() {
        let recording = crate::recording::read(case.name())
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        for answer in &recording.answers {
            for outcome in &answer.outcomes {
                sites += 1;
                let mut here = Vec::new();
                duplicates("", &outcome.transcript.root, &mut here);
                for one in here {
                    found.push(format!("{}: {one}", case.name()));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "{} site(s) share a name with a sibling, so the comparison pairs them by luck:\n{}",
        found.len(),
        found.join("\n")
    );
    // And the walk really read the recordings there are.
    assert!(sites > 0, "no recording holds a transcript");
}

/// The lab's cards of one GPU generation family each, by the words a row's venue names them in: the
/// NVIDIA cards, and the two RDNA3 cards.
const ALIKE: [&[&str]; 2] = [&["RTX 2080", "RTX 3090", "RTX 5080"], &RDNA3];
const RDNA3: [&str; 2] = ["780M", "RX 7900 XTX"];

/// The cases that an RX 550 answers otherwise than Metal and both cards of [`RDNA3`] answer as
/// Metal: jobs 137842 (RX 7900 XTX) and 137867 (Radeon 780M), for the authored programs
/// (`program-*`) 144445 and 144395, and for the cases of `RGB9E5Float` targets, which an RX 550 does
/// not offer, 146728 and 146727, for the buffer of mesh draw commands, for which it has no mesh
/// shaders, 160142 and 159858, for the pyramid of depths beside a stencil, whose small levels the
/// RX 550's driver reads from the wrong place, 192164 and 192538, and for the attachments drawn by
/// lot, which sample such a level, 196680 and 196675.
const RX_550_ALONE: [&str; 31] = [
    "attachments-drawn-by-lot",
    "border-swizzles-a8unorm",
    "border-swizzles-bgra8unorm",
    "border-swizzles-r16float",
    "border-swizzles-r8unorm",
    "border-swizzles-rg16float",
    "border-swizzles-rg8unorm",
    "border-swizzles-rgba16float",
    "border-swizzles-rgba8unorm",
    "depth-pyramid-levels-beside-a-stencil",
    "edge-functions-half",
    "failed-stencil-tests-beside-a-fetch-of-rgb9e5",
    "half-texel-nans-rgb9e5f",
    "half-write-nans-r16f",
    "half-write-nans-rg16f",
    "half-write-nans-rgba16f",
    "indirect-command-buffer-descriptor-properties",
    "mipmaps-of-a-drawn-line",
    "option-pairs-render-rgb9e5",
    "pixel-samplers-rgba16f-nearest-border",
    "pixel-samplers-rgba16f-nearest-zero",
    "pixel-samplers-rgba8-nearest-border",
    "pixel-samplers-rgba8-nearest-zero",
    "primitive-type-restart-indices",
    "program-kernel-pow-signed-zero-and-infinite-base",
    "program-kernel-wide-convert-and-math-leftovers",
    "program-tns-mm-edge",
    "program-tns-mm-flags",
    "program-tns-mm-float",
    "program-tns-mm-v2",
    "shader-packed-words",
];

/// Each case that one card of a family of [`ALIKE`] answers as Metal and another of it does not,
/// with that card. The RTX 5080 (NVIDIA 615.71.09) rounds the `half` of a 4:2:2 texel read at a
/// slot, where the RTX 3090 (NVIDIA 620.85.02) does not, in the same modules: jobs 121654 and
/// 121619. So it does the `half` unpacked from an 8-bit code, jobs 123648 and 123903, and from a
/// ten-bit one, which the RTX 2080 (NVIDIA 620.85.02) does not: job 136608. It alone loses stencil
/// beside a depth level that was written: jobs 130078, 130220 and 130439. A case of a stencil of its
/// own in each level shows that fault again (191684) and the RTX 2080 answers it as Metal (191405),
/// and so do two cases of the option pairs (148100 and 148099) and attachments drawn by lot (194781
/// and 194026); the RTX 3090 stands beside it by the first three jobs and has not run these four. In six more cases it
/// keeps the rounding of a conversion to `half` and back, sums a dot product as Metal does, and
/// packs Metal's sRGB code, where the RTX 2080 does not: jobs 132191 and 131757. The Radeon 780M
/// has unified memory as Metal's GPU has, and the RX 7900 XTX has not; and it takes a heap's depth
/// texture at an offset of 64 KiB, where the RX 7900 XTX asks for 128: jobs 146727 and 146728.
const AS_METAL: [(&str, &str); 23] = [
    ("texture-routes-slots", "RTX 5080"),
    ("program-kernel-pixel-types-narrow-wide", "RTX 5080"),
    ("program-hlf-half-buffer", "RTX 5080"),
    ("program-kernel-convert-rounding-modes", "RTX 5080"),
    ("program-kernel-srgb-pack-roundtrip", "RTX 5080"),
    ("program-nan-dot", "RTX 5080"),
    ("program-nan-dot-fast", "RTX 5080"),
    ("program-nan-narrow", "RTX 5080"),
    ("ten-bit-codes-unpacked", "RTX 5080"),
    (STENCIL_BESIDE_DEPTH, "RTX 3090"),
    (STENCIL_BESIDE_DEPTH, "RTX 2080"),
    (STENCIL_OF_EACH, "RTX 3090"),
    (STENCIL_OF_EACH, "RTX 2080"),
    (STENCIL_BY_LOT, "RTX 3090"),
    (STENCIL_BY_LOT, "RTX 2080"),
    ("option-pairs-transfer-into", "RTX 3090"),
    ("option-pairs-transfer-into", "RTX 2080"),
    ("option-pairs-transfer-out", "RTX 3090"),
    ("option-pairs-transfer-out", "RTX 2080"),
    ("device-answers-and-types", "780M"),
    ("option-pairs-transfer-into", "780M"),
    ("option-pairs-transfer-out", "780M"),
    ("option-pairs-transfer-across", "780M"),
];
const STENCIL_BESIDE_DEPTH: &str = "depth-written-in-one-level-or-slice-then-tested";
const STENCIL_OF_EACH: &str = "stencil-written-in-each-level-or-slice-then-tested";
const STENCIL_BY_LOT: &str = "attachments-with-depths-apart";

/// Each case of `rows` that names some cards of a family of [`ALIKE`] and not the others, with the
/// cards it leaves out but for [`AS_METAL`]'s.
fn cards_left_out(rows: &[crate::known_gaps::KnownGap]) -> Vec<String> {
    let mut left = Vec::new();
    for family in ALIKE {
        let mut cases = std::collections::BTreeMap::<&str, Vec<&str>>::new();
        for row in rows {
            let cards = cases.entry(&row.case).or_default();
            cards.extend(family.iter().filter(|&&card| row.venue.contains(card)));
        }
        for (case, cards) in cases {
            let missing: Vec<&str> = (family.iter().copied())
                .filter(|card| !cards.contains(card) && !AS_METAL.contains(&(case, *card)))
                .collect();
            if !cards.is_empty() && !missing.is_empty() {
                left.push(format!(
                    "{case}: no row for the {}",
                    missing.join(" or the ")
                ));
            }
        }
    }
    // AMD's two generations differ, so an RX 550's row asks whether the newer cards were replayed:
    // a row of either, or one of the driver's for every card of its own.
    let mut older = std::collections::BTreeSet::new();
    let mut newer = std::collections::BTreeSet::new();
    for row in rows {
        if row.venue.contains("RX 550") {
            older.insert(row.case.as_str());
        } else if ["RADV", "AMD Radeon"].contains(&row.venue.as_str())
            || RDNA3.iter().any(|card| row.venue.contains(card))
        {
            newer.insert(row.case.as_str());
        }
    }
    let unread = older
        .difference(&newer)
        .filter(|case| !RX_550_ALONE.contains(case));
    left.extend(unread.map(|case| format!("{case}: no row for the {}", RDNA3.join(" or the "))));
    left
}

/// A case that differs from Metal on one card of a family differs on every card of it, so a case
/// with rows for some of them alone was not replayed on the others, whose next replay would name
/// its sites as new gaps. The fix is that replay: on the cards left out, and their rows beside the
/// ones here. Where a card does answer as Metal alone of its family, [`AS_METAL`] names the case as an
/// exception, with the job that showed it.
#[test]
fn a_case_with_rows_for_one_card_has_rows_for_the_cards_like_it() {
    let rows = |venues: &[&str]| {
        let line = |venue: &&str| {
            format!("a-case\t{venue}\tdivergent\tcase/texel\t1 element differs\tThe device's own")
        };
        crate::known_gaps::parse(&venues.iter().map(line).collect::<Vec<_>>().join("\n")).unwrap()
    };
    assert_eq!(
        cards_left_out(&rows(&["RTX 2080", "NVIDIA GeForce RTX 5080 Laptop GPU"])),
        ["a-case: no row for the RTX 3090"]
    );
    assert_eq!(
        cards_left_out(&rows(&["AMD Radeon 780M", "RX 550", "NVIDIA"])),
        ["a-case: no row for the RX 7900 XTX"]
    );
    assert!(cards_left_out(&rows(&["780M", "RX 7900 XTX", "*", "Iris(R) Xe"])).is_empty());
    assert_eq!(
        cards_left_out(&rows(&["RX 550", "NVIDIA"])),
        ["a-case: no row for the 780M or the RX 7900 XTX"]
    );
    assert!(cards_left_out(&rows(&["RX 550", "RADV"])).is_empty());
    let ledger = crate::known_gaps::ledger().unwrap();
    for (case, card) in AS_METAL {
        let named = (ledger.iter()).any(|row| row.case == case && row.venue.contains(card));
        assert!(!named, "{case}: the {card} has a row");
    }
    for case in RX_550_ALONE {
        let named = |card| (ledger.iter()).any(|row| row.case == case && row.venue.contains(card));
        assert!(named("RX 550"), "{case}: the RX 550 has no row");
        let newer = RDNA3.into_iter().find(|card| named(card));
        assert_eq!(newer, None, "{case} has a row of a newer card");
    }
    let left = cards_left_out(&ledger);
    assert!(
        left.is_empty(),
        "known-gaps-rt.tsv leaves out cards of a family it names; replay these there:\n{}",
        left.join("\n")
    );
}

/// A driver that loses a colour write now and then has a `loses` row for the case and the device: a
/// word or two that differ once are counted, and do not fail the run, where two of the four replays
/// after answer as Metal and the others differ in other words. Three words, another venue and a third
/// such case fail it, and what a fault of ours would answer, which repeats, does: one that differs at
/// one word every time, one that does every other time, and one that differs in another shape.
#[test]
fn a_lost_colour_write_is_counted_and_nothing_else_passes_for_one() {
    use crate::known_gaps::{parse, Expectation};
    use crate::lost_writes::{lines, suspected, AGAIN};
    use crate::replay::Replayed;
    let names = ["lost-one", "lost-two", "lost-three"];
    let row =
        |case: &str| format!("{case}\tRADV NAVI31\tloses\tcase/*\tMesa 26.3.2\tthe driver's own");
    let ledger = parse(&names.map(row).join("\n")).unwrap();
    const DEVICE: &str = "a card (RADV NAVI31)";
    // What a case of four words answers where Metal has zeros.
    let replayed = |name: &'static str, ours: [u32; 4], device: &'static str| {
        let case = WordsCase::new(name, 4);
        let metal = case.transcript(words(&[0; 4]), "Completed", &[]);
        let recording = recording_of(&case, metal, 3);
        replay_against(
            &case,
            &mut StubSide::new(words(&ours)).on(device),
            &recording,
        )
    };
    const RIGHT: [u32; 4] = [0; 4];
    // Each case's first answer and the replays after it, as a replay judges them.
    let judged = |first: Vec<Replayed>, later: [[u32; 4]; AGAIN]| {
        let mut report = Report::new();
        for row in first {
            let suspect = suspected(&row, &ledger);
            let name = names.into_iter().find(|name| *name == row.case).unwrap();
            report.add(row);
            if let Some(mut suspect) = suspect {
                let mut later = later.into_iter();
                while suspect.is_open() {
                    suspect.answered(&replayed(name, later.next().unwrap(), DEVICE));
                }
                report.suspect(suspect);
            }
        }
        report
    };
    let gaps = |report: &Report| {
        let found = report.unexpected(&ledger);
        assert!(
            (found.iter()).all(|why| matches!(why, Expectation::Unlisted { .. })),
            "{found:?}"
        );
        found.len()
    };
    let one =
        |ours: [u32; 4], device: &'static str| vec![replayed("lost-one", ours, device).unwrap()];

    for ours in [[7, 0, 0, 0], [7, 0, 0, 9]] {
        let report = judged(one(ours, DEVICE), [RIGHT; AGAIN]);
        assert_eq!(gaps(&report), 0, "{ours:?}");
        // It stays a divergent row, and is not compliant.
        assert_eq!(report.counts().get("divergent"), Some(&1));
        assert!(!report.is_compliant());
        let printed = lines(report.rows(), report.suspects(), &ledger);
        assert!(
            printed.contains("\nlost colour write: lost-one on "),
            "{printed}"
        );
        assert!(printed.ends_with("\n1 lost colour write\n"), "{printed}");
    }
    let three = judged(one([7, 8, 9, 0], DEVICE), [RIGHT; AGAIN]);
    assert_eq!(gaps(&three), 1);
    let printed = lines(three.rows(), three.suspects(), &ledger);
    assert!(printed.ends_with("\n0 lost colour writes\n"), "{printed}");

    // The first replay loses a write in word 0; what the four after it answer, how many gaps that is
    // and what the log says. A loss moves, and two of the four are right.
    const FIRST: [u32; 4] = [7, 0, 0, 0];
    let (moved, elsewhere) = ([0, 0, 1, 0], [0, 5, 0, 0]);
    let repeats = "a later replay differs at an element that differed before";
    for (later, count, says) in [
        (
            [RIGHT, moved, RIGHT, RIGHT],
            0,
            "right in 3 of 4 replays after",
        ),
        (
            [moved, RIGHT, elsewhere, RIGHT],
            0,
            "right in 2 of 4 replays after",
        ),
        // A fault that hits one word every time, and one that does every other time.
        ([FIRST; AGAIN], 1, repeats),
        ([RIGHT, FIRST, RIGHT, FIRST], 1, repeats),
        // The word's value need not repeat, and nor need the first replay's word.
        ([RIGHT, [9, 0, 0, 0], RIGHT, RIGHT], 1, repeats),
        ([moved, RIGHT, moved, RIGHT], 1, repeats),
        // The last of two words counts as the first does.
        ([RIGHT, [0, 3, 0, 4], RIGHT, [0, 0, 0, 5]], 1, repeats),
        (
            [RIGHT, [0, 1, 2, 3], RIGHT, RIGHT],
            1,
            "a later replay differs as no lost write does",
        ),
        (
            [RIGHT, moved, elsewhere, [0, 0, 0, 2]],
            1,
            "too few later replays answer as Metal",
        ),
    ] {
        let report = judged(one(FIRST, DEVICE), later);
        let printed = lines(report.rows(), report.suspects(), &ledger);
        assert_eq!(gaps(&report), count, "{later:?}: {printed}");
        assert!(printed.contains(says), "{later:?}: {printed}");
        let named = if count == 0 {
            "\nlost colour"
        } else {
            "\nnot a lost colour"
        };
        assert!(printed.contains(named), "{later:?}: {printed}");
        let end = if count == 0 {
            "\n1 lost colour write\n"
        } else {
            "\n0 lost colour writes\n"
        };
        assert!(printed.ends_with(end), "{later:?}: {printed}");
    }
    // The log alone holds what each replay answered, by site and element with both values.
    let report = judged(one(FIRST, DEVICE), [RIGHT, moved, FIRST, RIGHT]);
    let printed = lines(report.rows(), report.suspects(), &ledger);
    for answer in [
        "[image 0, row 0, 0] Metal 0 (0x0), ours 7 (0x7) | replay 1 after it: as Metal | ",
        " | replay 2 after it: case/",
        "1 element: [image 0, row 1, 0] Metal 0 (0x0), ours 1 (0x1) | replay 3 after it: ",
    ] {
        assert!(printed.contains(answer), "{printed}");
    }
    assert!(!printed.contains("replay 4"), "{printed}");

    // The words are counted a look, and two looks that differ at one element are one write.
    let twice = |ours: [u32; 4]| {
        let mut rows = one([7, 0, 0, 0], DEVICE);
        let later = one(ours, DEVICE).remove(0).verdict;
        let (Verdict::Divergent { found, .. }, Verdict::Divergent { found: more, .. }) =
            (&mut rows[0].verdict, later)
        else {
            panic!("each differs from Metal");
        };
        found.extend(more);
        let report = judged(rows, [RIGHT; AGAIN]);
        let printed = lines(report.rows(), report.suspects(), &ledger);
        (gaps(&report), printed)
    };
    for (later, seen, count) in [
        (
            [7, 0, 0, 9],
            ": 1 place, 2 looks, ",
            "\n1 lost colour write\n",
        ),
        (
            [0, 0, 0, 9],
            ": 2 places, 2 looks, ",
            "\n2 lost colour writes\n",
        ),
    ] {
        let (found, printed) = twice(later);
        assert_eq!(found, 0);
        assert!(printed.contains(seen), "{printed}");
        assert!(printed.ends_with(count), "{printed}");
    }
    assert!(twice([7, 8, 9, 0]).0 > 0);

    let elsewhere = judged(one([7, 0, 0, 0], "another card"), [RIGHT; AGAIN]);
    assert_eq!(gaps(&elsewhere), 1);
    assert_eq!(lines(elsewhere.rows(), elsewhere.suspects(), &ledger), "");

    let each = |names: &[&'static str]| -> Vec<Replayed> {
        (names.iter().copied())
            .map(|name| replayed(name, [7, 0, 0, 0], DEVICE).unwrap())
            .collect()
    };
    assert_eq!(gaps(&judged(each(&names[..2]), [RIGHT; AGAIN])), 0);
    let all = judged(each(&names), [RIGHT; AGAIN]);
    assert_eq!(gaps(&all), 3);
    let printed = lines(all.rows(), all.suspects(), &ledger);
    assert!(printed.ends_with("\n3 lost colour writes\n"), "{printed}");
    assert!(printed.contains("so each fails the run"), "{printed}");

    // A case that lost nothing holds its row, and a replay on another driver says so.
    let right = judged(one([0; 4], DEVICE), [RIGHT; AGAIN]);
    assert_eq!(gaps(&right), 0);
    let printed = lines(right.rows(), right.suspects(), &ledger);
    assert!(printed.contains("see whether it still loses"), "{printed}");
    // One venue, and no site of its own.
    assert!(parse("a-case\t*\tloses\tcase/*\tMesa 26.3.2\tthe driver's own").is_err());
    assert!(parse("a-case\tRADV\tloses\tcase/out\tMesa 26.3.2\tthe driver's own").is_err());
}

/// The bug class: the replays of a part of the cases with their work cut held a lost colour write
/// against the ledger's `divergent` rows alone, so a card whose `loses` row names the case turned them
/// red. They judge it as a whole replay does: a word or two of a case that is listed for the card are
/// known and counted where the replays after show them no more; three words, a card no row names, a
/// word that differs again and a third such case are not.
#[test]
fn a_part_of_the_cases_judges_a_lost_colour_write_as_a_whole_replay_does() {
    use crate::known_gaps::parse;
    use crate::part::Part;
    use crate::replay::ReplayError;
    const DEVICE: &str = "a card (RADV NAVI31)";
    const RIGHT: [u32; 4] = [0; 4];
    let names = ["lost-one", "lost-two", "lost-three"];
    let row =
        |case: &str| format!("{case}\tRADV NAVI31\tloses\tcase/*\tMesa 26.3.2\tthe driver's own");
    let ledger = parse(&names.map(row).join("\n")).unwrap();
    // What a case of four words answers where Metal has zeros.
    let replayed = |name: &'static str, ours: [u32; 4], device: &'static str| {
        let case = WordsCase::new(name, 4);
        let metal = case.transcript(words(&RIGHT), "Completed", &[]);
        replay_against(
            &case,
            &mut StubSide::new(words(&ours)).on(device),
            &recording_of(&case, metal, 3),
        )
    };
    // The part of one case that answers `first`, then `later` each time, and how often it was replayed
    // again.
    let part = |name, first: [u32; 4], later: [u32; 4], device| {
        let (mut part, mut again) = (Part::default(), 0);
        part.takes(replayed(name, first, device), &ledger, || {
            again += 1;
            replayed(name, later, device)
        });
        (part, again)
    };

    for few in [[7, 0, 0, 0], [7, 0, 0, 9]] {
        let (held, again) = part("lost-one", few, RIGHT, DEVICE);
        assert_eq!(again, crate::lost_writes::AGAIN);
        let (wrong, lost) = held.came_to(&ledger);
        assert!(wrong.is_empty(), "{few:?}: {wrong:?}");
        assert!(lost.contains("\nlost colour write: lost-one on "), "{lost}");
        assert!(lost.ends_with("\n1 lost colour write\n"), "{lost}");
    }
    for (first, device) in [([7, 8, 9, 0], DEVICE), ([7, 0, 0, 0], "another card")] {
        let (held, again) = part("lost-one", first, RIGHT, device);
        let (wrong, lost) = held.came_to(&ledger);
        assert_eq!((again, wrong.len()), (0, 1), "{device}: {wrong:?}");
        assert_eq!(lost, "");
    }
    // A fault of ours repeats.
    let (wrong, lost) = (part("lost-one", [7, 0, 0, 0], [7, 0, 0, 0], DEVICE).0).came_to(&ledger);
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(lost.contains("not a lost colour write: lost-one"), "{lost}");
    assert!(lost.ends_with("\n0 lost colour writes\n"), "{lost}");

    // Two cases of a part may lose one, and no third; what else is wrong stays wrong beside them.
    let of = |names: &[&'static str]| {
        let mut all = Part::default();
        for name in names {
            all.extend(part(name, [7, 0, 0, 0], RIGHT, DEVICE).0);
        }
        all
    };
    of(&names[..2]).holds(&ledger);
    assert_eq!(of(&names).came_to(&ledger).0.len(), 3);
    let mut all = of(&names[..2]);
    all.fails("a case hung".to_owned());
    let (case, why) = ("lost-one".to_owned(), "none".to_owned());
    all.takes(Err(ReplayError::NoRecording { case, why }), &ledger, || {
        unreachable!("a case that could not be replayed is not replayed again")
    });
    assert_eq!(
        all.came_to(&ledger).0,
        ["a case hung", "lost-one: no recording (none)"]
    );
}

/// The committed ledger parses, every row names a gap, and each row's case is a real case.
///
/// A row whose case has been renamed away would otherwise read as "no longer held" forever, or
/// never be held at all, and either way the row would stop meaning anything.
#[test]
fn the_known_gaps_ledger_parses_and_names_real_cases() {
    let ledger = crate::known_gaps::ledger().unwrap();
    assert!(
        !ledger.is_empty(),
        "the ledger is empty; drop the machinery"
    );
    let cases = crate::cases::all();
    let names: std::collections::BTreeSet<&str> = cases.iter().map(|case| case.name()).collect();
    for known in &ledger {
        assert!(
            known.of_every_case() || names.contains(known.case.as_str()),
            "{}: no such case",
            known.case
        );
        assert!(
            known.of_every_case() || known.site.starts_with("case/"),
            "{known:?}"
        );
        assert!(!known.answer.is_empty(), "{known:?}");
        // A row says where it is expected, and says "everywhere" in words rather than by leaving
        // the field blank.
        assert!(!known.venue.is_empty(), "{known:?}");
        // A row is an open bug, so it says where the fix belongs.
        assert!(
            known.waiting_on.len() > 40,
            "{}: the gap is not described: {}",
            known.case,
            known.waiting_on
        );
    }
    // Every divergent row's site must be one its case's committed recording actually holds. A row
    // for a site that cannot exist is otherwise committable and silently unheld: one stream in this
    // round nearly added a row for `case/texels/argb8` of a case whose `argb8` leg refuses at the
    // pipeline and so produces no texels at all, and it was caught only because a hand count
    // disagreed with a parser's. This makes that near-miss impossible without a device. A refused
    // row's site is where our side's run stopped, a step of the case's program that Metal's
    // transcript need not hold (`case/write-program/renderCommandEncoder`, a label setter's
    // `set-label-0`), so it is held by the replay alone. So is a site our run alone prints, which
    // the row then says: what a probe tells of a wrong answer, and Metal's recording must not hold.
    let mut recordings = std::collections::BTreeMap::new();
    for known in ledger
        .iter()
        .filter(|known| known.expects == crate::known_gaps::Expects::Divergent)
    {
        let recording = recordings
            .entry(known.case.as_str())
            .or_insert_with_key(|case| {
                crate::recording::read(case).unwrap_or_else(|why| panic!("{case}: {why}"))
            });
        let held = recording.answers.iter().any(|answer| {
            answer
                .outcomes
                .iter()
                .any(|outcome| site_exists(&outcome.transcript.root, "case", &known.site))
        });
        assert_eq!(
            held,
            known.answer != "only ours observed this site",
            "{}: the committed recording and the row disagree on the site {}. A row's site is the \
             one the report prints, and a site the case never produces can never be held in either \
             direction",
            known.case,
            known.site
        );
    }
}

/// The ledger holds a gap in one row, and the suite holds a case once. A landing that merges its
/// lines with another's can leave a row or a case in twice, and a replay says nothing of it: a
/// row's twin covers what the row covers, and a case's twin answers what the case answers.
#[test]
fn the_ledger_holds_a_gap_once_and_the_suite_a_case_once() {
    let twice = |keys: Vec<String>| {
        let mut seen = std::collections::BTreeSet::new();
        keys.into_iter()
            .filter(|key| !seen.insert(key.clone()))
            .collect::<Vec<_>>()
    };
    let rows = crate::known_gaps::ledger().unwrap().into_iter().map(|row| {
        // A row of every case is told from the next by the call its answer names.
        let call = match row.of_every_case() {
            true => row.answer.as_str(),
            false => "",
        };
        format!(
            "{} on {}, {} at {}{call}",
            row.case, row.venue, row.expects, row.site
        )
    });
    let rows = twice(rows.collect());
    assert!(
        rows.is_empty(),
        "known-gaps-rt.tsv has two rows for one gap:\n{}",
        rows.join("\n")
    );
    let cases = crate::cases::all().into_iter();
    let cases = twice(cases.map(|case| case.name().to_owned()).collect());
    assert!(
        cases.is_empty(),
        "the suite holds a case twice:\n{}",
        cases.join("\n")
    );
}

/// A row of every case covers a refusal by the very error it names, wherever it is met, and nothing
/// else: another error at the same site, a divergence, or a call it does not name stays a new gap. It
/// is no other reason's and no one venue's, and a row of one case saying the same again is refused.
#[test]
fn a_row_of_every_case_covers_its_own_error_alone() {
    use crate::known_gaps::{against, parse, Expectation};
    let row = |case: &str, venue: &str, expects: &str, site: &str, gap: &str| {
        format!("{case}\t{venue}\t{expects}\t{site}\tErr(Unavailable({{call: \"label\"}}))\t{gap}")
    };
    let own = "refused: the consumer's own (label). The consumer keeps the label it set.";
    let once = row("*", "*", "refused", "*", own);
    let ledger = parse(&once).unwrap();
    assert!(ledger[0].of_every_case());

    let case = LedgerCase::new("ledger-label");
    let recording = recording_of(&case, case.metal(7), 3);
    let run = |failure: Failure| {
        let mut side = StubSide::new(words(&[7])).refusing("texture", failure);
        replay_against(&case, &mut side, &recording).unwrap()
    };
    let label = run(Failure::unavailable("label"));
    assert_eq!(against(std::slice::from_ref(&label), &ledger), Vec::new());
    let other = run(Failure::unavailable("resourceOptions"));
    let found = against(std::slice::from_ref(&other), &ledger);
    assert!(
        matches!(
            found.as_slice(),
            [Expectation::Unlisted { listed: None, .. }]
        ),
        "{found:?}"
    );

    let words = "the runtime refuses what Metal does";
    for wider in [
        row("*", "*", "refused", "*", words),
        row("*", "llvmpipe", "refused", "*", own),
        row("*", "*", "divergent", "*", own),
        row("*", "*", "refused", "case/facts/label", own),
        row("a-case", "*", "refused", "*", own),
    ] {
        let why = parse(&wider).unwrap_err();
        assert!(why.contains("a row of every case"), "{wider}: {why}");
    }
    let again = row("a-case", "*", "refused", "case/facts/label", own);
    let why = parse(&format!("{once}\n{again}")).unwrap_err();
    assert!(why.contains("says again"), "{why}");
}

/// A malformed ledger is refused rather than read loosely: a row must carry all six fields, must
/// name a verdict the ledger can carry, must say which venue it holds on, and must name the gap it
/// waits on.
#[test]
fn a_ledger_row_missing_a_field_is_refused() {
    let parse = crate::known_gaps::parse;
    assert!(parse("# just a comment\n\n").unwrap().is_empty());
    let row =
        "a-case\t*\trefused\tcase/map\tErr(Error::Invalid)\tthe runtime refuses what Metal does";
    assert_eq!(parse(row).unwrap().len(), 1);
    let why = parse("a-case\t*\trefused\tcase/map\tErr(Error::Invalid)\t").unwrap_err();
    assert!(why.contains("names no gap"), "{why}");
    let why = parse("a-case\t*\trefused\tcase/map").unwrap_err();
    assert!(why.contains("six"), "{why}");
    // An unrecorded case and a stale recording are never written down, so no other word parses.
    let why = parse("a-case\t*\tunrecorded\tcase/map\tnothing\tsome gap").unwrap_err();
    assert!(why.contains("refused"), "{why}");
    assert!(why.contains("divergent"), "{why}");
    // "Everywhere" is said in words. An empty field is a row nobody scoped, which would read as a
    // venue pattern matching nothing.
    let why = parse("a-case\t\trefused\tcase/map\tErr(Error::Invalid)\tsome gap").unwrap_err();
    assert!(why.contains("names no venue"), "{why}");
    // A case kept off a driver that ends the process names the driver's version.
    let why = parse("a-case\tllvmpipe\tends\tcase/*\tLLVM ERROR\ta driver's bug").unwrap_err();
    assert!(why.contains("names the version"), "{why}");
    let row = parse("a-case\tllvmpipe\tdivergent\tcase/out\tMetal 1, ours 2\ta gap of ours")
        .unwrap()
        .remove(0);
    assert_eq!(row.expects, crate::known_gaps::Expects::Divergent);
    assert_eq!(row.venue, "llvmpipe");
}

/// A row of a driver that ends the process keeps its case off that version of the driver and no
/// other, and holds while the case does not run there: a run that ran it reads the row as gone.
#[test]
fn a_case_a_driver_ends_the_process_in_is_kept_off_that_version() {
    use crate::known_gaps::{against, ending, parse, Expectation};
    let rows = parse(
        "program-step-refusal\tdriver 23.1\tends\tcase/*\tLLVM ERROR\tdriver: the compiler aborts",
    )
    .unwrap();
    let ends = venue_named("a driver 23.1.1");
    assert!(ending(&rows, "program-step-refusal", &ends).is_some());
    assert!(ending(&rows, "another-case", &ends).is_none());
    assert!(ending(&rows, "program-step-refusal", &venue_named("a driver 24.0")).is_none());

    let case = ProgramCase::new("program-step-refusal");
    let recording = recording_of(&case, case.metal(), 3);
    let mut side = StubSide::new(Vec::new());
    let mut row = replay_against(&case, &mut side, &recording).unwrap();
    row.venue = ends;
    let [Expectation::NoLongerHeld { .. }] = against(std::slice::from_ref(&row), &rows)[..] else {
        panic!("the case ran, and the row still holds");
    };
    row.verdict = Verdict::LacksFeature {
        needs: "a driver the case does not end the process in (LLVM ERROR)".to_owned(),
    };
    assert_eq!(against(std::slice::from_ref(&row), &rows), Vec::new());
}

/// Whether `want` is the path of `node` or of anything under it, with `node` sitting at `at`.
///
/// The path is built the way the comparison's walk builds it, and for the same reason it has to
/// descend into the **value** as well as into the children: a node's name may itself carry
/// slashes, and a site may lie inside a variant (`.../Ok`) or a field (`.../tail_size_in_bytes`),
/// which is where the sparse tails' sites live. A guard that only walked the nodes would have
/// rejected thirteen legitimate rows -- it did, which is how this was found.
fn site_exists(node: &Node, at: &str, want: &str) -> bool {
    if at == want {
        return true;
    }
    if value_holds(&node.observed.value, at, want) {
        return true;
    }
    node.children
        .iter()
        .any(|child| site_exists(child, &format!("{at}/{}", child.name), want))
}

/// [`site_exists`] through a value: a variant adds its name, a field its key, a list element its
/// index, exactly as `compare`'s walk does.
fn value_holds(value: &Value, at: &str, want: &str) -> bool {
    if at == want {
        return true;
    }
    match value {
        Value::Variant { name, payload } => value_holds(payload, &format!("{at}/{name}"), want),
        Value::Fields(fields) => fields
            .iter()
            .any(|(name, held)| value_holds(held, &format!("{at}/{name}"), want)),
        Value::List(values) => values
            .iter()
            .enumerate()
            .any(|(index, held)| value_holds(held, &format!("{at}/{index}"), want)),
        _ => false,
    }
}

/// A venue, for a test that holds a row against one venue and not another.
fn venue_named(device: &str) -> Venue {
    Venue {
        device: device.to_owned(),
        driver: "stub".to_owned(),
        api: "none".to_owned(),
        lossless_compression: true,
        host: None,
    }
}

/// A CPU implementation's venue names its host's widest vector instruction set (`Venue::host`),
/// which llvmpipe's compiler targets: one Mesa 26.2.6 build (LLVM 23.1.4) stores the `x3` sites of
/// `fetch-ordered-*-srgb` and the `one-one-subtract` site of `blend-interaction-format-srgb8` a code
/// from Metal's at other texels on a host with AVX-512 than on one with AVX2 alone, which its device
/// name and driver do not tell apart. A GPU's description carries no host.
#[test]
fn a_cpu_venue_is_told_apart_by_its_hosts_vector_set() {
    let venue = |host: Option<&str>| crate::case::Venue {
        device: "llvmpipe (LLVM 23.1.4, 256 bits)".to_owned(),
        driver: "vendor 0x10005 device 0x0000".to_owned(),
        api: "1.4".to_owned(),
        lossless_compression: false,
        host: host.map(str::to_owned),
    };
    let avx2 = venue(Some("x86-64 AVX2"));
    let avx512 = venue(Some("x86-64 AVX-512"));
    assert_eq!(
        avx2.to_string(),
        "llvmpipe (LLVM 23.1.4, 256 bits) on x86-64 AVX2 (vendor 0x10005 device 0x0000, API 1.4)"
    );
    assert_ne!(avx2.to_string(), avx512.to_string());
    assert_eq!(
        venue(None).to_string(),
        "llvmpipe (LLVM 23.1.4, 256 bits) (vendor 0x10005 device 0x0000, API 1.4)"
    );
    // This host's, which names its architecture.
    let host = crate::case::host_vector_isa();
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x86-64 ",
        "aarch64" => "AArch64 ",
        other => other,
    };
    assert!(host.starts_with(arch), "{host}");
}

/// A runtime venue names the runtime's form before its driver (`rt_side::runtime_form`): a row of
/// an answer only the attachment feedback loop gives, named `metal2vulkan-runtime on <driver>`,
/// covers the device with the loop and not the same device without it, where a case whose
/// translation needs the loop lacks the feature; a row naming the device covers both.
#[test]
fn a_row_of_the_loops_answer_covers_the_device_with_the_loop_alone() {
    use crate::known_gaps::{Expects, KnownGap};
    let venue = |looped| Venue {
        device: "llvmpipe (LLVM 23.1.1, 256 bits)".to_owned(),
        driver: format!(
            "{} on llvmpipe Mesa 26.2.4",
            crate::rt_side::runtime_form(looped, true, true)
        ),
        api: "1.4".to_owned(),
        lossless_compression: false,
        host: Some("x86-64 AVX2".to_owned()),
    };
    let row = |venue: &str| KnownGap {
        case: "xr-fetch-planes-draw-half".to_owned(),
        venue: venue.to_owned(),
        expects: Expects::Divergent,
        site: "case/reads".to_owned(),
        answer: "21678 elements differ (F32)".to_owned(),
        waiting_on: "the loop's answer".to_owned(),
    };
    let looped = row("metal2vulkan-runtime on llvmpipe");
    assert!(looped.covers_venue(&venue(true)), "{}", venue(true));
    assert!(!looped.covers_venue(&venue(false)), "{}", venue(false));
    let device = row("llvmpipe");
    assert!(device.covers_venue(&venue(true)) && device.covers_venue(&venue(false)));
}

/// A host is asked for the handles it has: no refusal on macOS or Linux names an NT handle, and none
/// on Windows an fd.
#[test]
fn a_surface_is_asked_for_under_the_handles_its_host_has() {
    use crate::case::SurfaceRoute;
    use crate::rt_side::surface_handles;
    use metal2vulkan_runtime::ExportHandle;
    for route in [SurfaceRoute::VaApi, SurfaceRoute::Nvidia] {
        assert_eq!(surface_handles(route, true), [ExportHandle::OpaqueWin32]);
        let unix = surface_handles(route, false);
        assert!(!unix.contains(&ExportHandle::OpaqueWin32), "{unix:?}");
        assert_eq!(unix.last(), Some(&ExportHandle::OpaqueFd));
    }
}

/// A runtime venue names each form the device lacks as a phrase of its own
/// (`rt_side::runtime_form`): the attachment feedback loop, and, on a device whose surfaces are
/// dma-bufs (`rt_side::dma_buf_surfaces`), `VK_EXT_image_drm_format_modifier` (the copy form of a
/// dma-buf surface), so a row naming one absence covers every device that lacks it, whatever else
/// it lacks, and no device that has it. Linux's lavapipe is named as before, with modifiers and
/// through the shim that hides them and the loop; a macOS-shaped device (a Unix host whose driver
/// enables no `VK_EXT_external_memory_dma_buf`) and a Windows-shaped one (no Unix host), each
/// without modifiers, name no modifier, and their buffers' export is never asked.
#[test]
fn a_venue_names_each_form_its_device_lacks() {
    use crate::known_gaps::{Expects, KnownGap};
    use crate::rt_side::{dma_buf_surfaces, runtime_form};
    use std::ffi::CStr;
    let unasked = || -> bool { panic!("the dma-buf export asked without the handle's extensions") };
    let lavapipe: [&CStr; 3] = [
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
        ash::ext::queue_family_foreign::NAME,
    ];
    let linux = dma_buf_surfaces(true, &lavapipe, || true);
    assert!(linux, "lavapipe's dma-buf export");
    assert!(
        !dma_buf_surfaces(true, &lavapipe, || false),
        "no export, no dma-buf surface"
    );
    let macos: [&CStr; 2] = [
        ash::khr::portability_subset::NAME,
        ash::ext::external_memory_host::NAME,
    ];
    let windows: [&CStr; 2] = [
        ash::khr::external_memory_win32::NAME,
        ash::ext::image_drm_format_modifier::NAME,
    ];
    let (macos, windows) = (
        dma_buf_surfaces(true, &macos, unasked),
        dma_buf_surfaces(false, &windows, unasked),
    );
    assert!(!macos && !windows, "macOS {macos}, Windows {windows}");
    // Linux: the default lavapipe venue and the shim's, exactly as before.
    assert_eq!(runtime_form(true, linux, true), "metal2vulkan-runtime");
    assert_eq!(
        runtime_form(false, linux, false),
        "metal2vulkan-runtime without the attachment feedback loop and without format modifiers"
    );
    assert_eq!(
        runtime_form(false, linux, true),
        "metal2vulkan-runtime without the attachment feedback loop"
    );
    assert_eq!(
        runtime_form(true, linux, false),
        "metal2vulkan-runtime without format modifiers"
    );
    // macOS and Windows, neither with modifiers: no modifier named.
    for (shape, dma_bufs) in [("macOS", macos), ("Windows", windows)] {
        assert_eq!(
            runtime_form(true, dma_bufs, false),
            "metal2vulkan-runtime",
            "{shape}"
        );
        assert_eq!(
            runtime_form(false, dma_bufs, false),
            "metal2vulkan-runtime without the attachment feedback loop",
            "{shape}"
        );
    }
    let venue = |looped, modifiers| Venue {
        device: "llvmpipe (LLVM 23.1.1, 256 bits)".to_owned(),
        driver: format!(
            "{} on llvmpipe Mesa 26.2.4",
            runtime_form(looped, linux, modifiers)
        ),
        api: "1.4".to_owned(),
        lossless_compression: false,
        host: Some("x86-64 AVX2".to_owned()),
    };
    let row = |venue: &str| KnownGap {
        case: "surface-textures-420v-luma-r8".to_owned(),
        venue: venue.to_owned(),
        expects: Expects::Refused,
        site: "case/replace-region".to_owned(),
        answer: "the CPU reaches no Private or Memoryless texture".to_owned(),
        waiting_on: "the copy form's planes".to_owned(),
    };
    let all = [(true, true), (false, true), (true, false), (false, false)];
    let covered = |row: &KnownGap| all.map(|(l, m)| row.covers_venue(&venue(l, m)));
    assert_eq!(
        covered(&row("without format modifiers on llvmpipe")),
        [false, false, true, true]
    );
    assert_eq!(
        covered(&row("without the attachment feedback loop")),
        [false, true, false, true]
    );
    assert_eq!(
        covered(&row("metal2vulkan-runtime on llvmpipe")),
        [true, false, false, false]
    );
    // The layouts and the halves stand behind the driver: a row of the driver's covers each, one of
    // an absence the devices without it alone.
    let behind = |unified, halves| {
        let mut venue = venue(true, true);
        (venue.driver).push_str(crate::rt_side::layouts_form(unified));
        (venue.driver).push_str(crate::rt_side::halves_form(halves));
        venue
    };
    for (named, covers) in [
        ("without unified image layouts", [false, true, false, true]),
        ("without 16-bit floats", [false, false, true, true]),
        ("metal2vulkan-runtime on llvmpipe", [true; 4]),
        // Several patterns cover the venues that match each; one behind `!`, those that do not.
        (
            "llvmpipe & without 16-bit floats",
            [false, false, true, true],
        ),
        ("NVIDIA & without 16-bit floats", [false; 4]),
        (
            "llvmpipe & !without 16-bit floats",
            [true, true, false, false],
        ),
        (
            "!without 16-bit floats & without unified image layouts",
            [false, true, false, false],
        ),
    ] {
        let row = row(named);
        let got = [(true, true), (false, true), (true, false), (false, false)]
            .map(|(unified, halves)| row.covers_venue(&behind(unified, halves)));
        assert_eq!(got, covers, "{named}");
    }
}

/// A refused row covers the refusal it names and no other: the same case refused at the same site
/// for another reason is a new gap, and the row's own refusal is no longer held, so a listed
/// refusal never stands for a different one.
#[test]
fn a_ledger_row_covers_only_the_refusal_it_names() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, EVERY_VENUE};
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let refused_by = |why: &str| {
        let mut side = StubSide::new(Vec::new())
            .refusing("dispatch", Failure::named("Error::Unsupported", why));
        replay_against(&case, &mut side, &recording).unwrap()
    };
    let one = refused_by("a draw with Points is not built");
    let found = against(std::slice::from_ref(&one), &[]);
    let [Expectation::Unlisted { site, answer, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    let listed = vec![KnownGap {
        case: "words".to_owned(),
        venue: EVERY_VENUE.to_owned(),
        expects: Expects::Refused,
        site: site.clone(),
        answer: answer.clone(),
        waiting_on: "the stub refuses the dispatch, which is the point of the stub".to_owned(),
    }];
    assert_eq!(against(std::slice::from_ref(&one), &listed), Vec::new());

    // The same site refused for another reason: the row covers neither the new refusal nor its
    // own, which the run no longer holds.
    let other = refused_by("a render pass with NoAttachment is not built");
    let found = against(std::slice::from_ref(&other), &listed);
    assert!(
        matches!(
            found.as_slice(),
            [Expectation::Unlisted { site: at, .. }, Expectation::NoLongerHeld { .. }] if at == site
        ),
        "{found:?}"
    );
}

/// The ledger is an expectation held in both directions, and it changes no verdict.
#[test]
fn the_ledger_fails_on_a_new_refusal_and_on_one_that_is_gone() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, EVERY_VENUE};
    let case = WordsCase::new("words", 2);
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let mut side = StubSide::new(Vec::new()).refusing(
        "dispatch",
        Failure::named("Error::Invalid", "the encoder refused the dispatch"),
    );
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    // The verdict is untouched by any ledger: a refusal stays a refusal and stays non-compliant.
    assert_eq!(replayed.verdict.word(), "refused");
    assert!(!replayed.verdict.is_compliant());
    let rows = vec![replayed];

    // Nothing written down: the refusal is a new gap and fails the run.
    let found = against(&rows, &[]);
    assert_eq!(found.len(), 1, "{found:?}");
    let Expectation::Unlisted {
        case: named,
        expects,
        site,
        answer,
        ..
    } = &found[0]
    else {
        panic!("{found:?}");
    };
    assert_eq!(named, "words");
    assert_eq!(*expects, Expects::Refused);
    assert_eq!(site, "case/dispatch");

    // Written down exactly: nothing unexpected, so the run may exit 0.
    let listed = vec![KnownGap {
        case: "words".to_owned(),
        venue: EVERY_VENUE.to_owned(),
        expects: Expects::Refused,
        site: site.clone(),
        answer: answer.clone(),
        waiting_on: "the stub refuses the dispatch, which is the point of the stub".to_owned(),
    }];
    assert_eq!(against(&rows, &listed), Vec::new());

    // The row's identity is the verdict it expects as well as the site and the answer: the same
    // site written down as a divergence does not cover a refusal.
    let mut as_divergence = listed.clone();
    as_divergence[0].expects = Expects::Divergent;
    let found = against(&rows, &as_divergence);
    assert_eq!(found.len(), 2, "{found:?}");

    // The direction that keeps the file from rotting: the same ledger against a run that did NOT
    // refuse fails, and says the row must go.
    let mut clean = StubSide::new(words(&[1, 2]));
    let passed = replay_against(&case, &mut clean, &recording).unwrap();
    assert_eq!(passed.verdict.word(), "exact");
    let found = against(std::slice::from_ref(&passed), &listed);
    assert_eq!(found.len(), 1, "{found:?}");
    let Expectation::NoLongerHeld { gap, .. } = &found[0] else {
        panic!("{found:?}");
    };
    assert_eq!(gap.case, "words");
    let printed = found[0].to_string();
    assert!(printed.contains("no longer refuses"), "{printed}");
    assert!(printed.contains("drop the row"), "{printed}");

    // A row is held only against the cases a run selected, so replaying one case does not read
    // every other row as fixed.
    let elsewhere = vec![KnownGap {
        case: "another-case".to_owned(),
        venue: EVERY_VENUE.to_owned(),
        expects: Expects::Refused,
        site: "case/map".to_owned(),
        answer: "Err(Error::Invalid)".to_owned(),
        waiting_on: "a gap of some other case, which this run did not select".to_owned(),
    }];
    assert_eq!(
        against(&rows, &elsewhere).len(),
        1,
        "the unlisted one alone"
    );

    // An unrecorded case is never a ledger row: only a refusal and a divergence are.
    let stale = crate::replay::Replayed {
        case: "words".to_owned(),
        venue: venue_named("stub"),
        verdict: Verdict::Unrecorded {
            why: "no Metal answer at macOS 99".to_owned(),
        },
        allowances: Default::default(),
        measured_on: None,
        ours: Sites::new().finish(),
    };
    let found = against(std::slice::from_ref(&stale), &[]);
    assert!(
        matches!(found.as_slice(), [Expectation::NotLedgerable { .. }]),
        "{found:?}"
    );

    // Nor does an unrecorded case read its own rows as fixed. It compared nothing, so the run
    // holds no opinion about them: the only thing it says is that the case is not ledgerable.
    // Reading them as fixed is what reported two live rows as retirable on a host whose `llvm-as`
    // was not the recording Mac's.
    let found = against(std::slice::from_ref(&stale), &listed);
    assert!(
        matches!(found.as_slice(), [Expectation::NotLedgerable { .. }]),
        "an unrecorded case retires nothing: {found:?}"
    );
}

/// A row that names a venue is held on that venue, in **both** directions, and nowhere else.
///
/// The gap this closes: a row was global, so a case that plain Metal answers and we refuse on one
/// venue for a structural reason — while the same pipeline translates on another — could not be
/// written down at all. The row was needed by one run and failed the other for existing.
///
/// It is held on a case of this test's own ([`LedgerCase`]) rather than on a real one, because a
/// test over a real case can only hold the gaps that case happens to have today: the day the
/// product fixes one, such a test stops proving anything without saying so.
#[test]
fn a_venue_scoped_row_is_held_on_its_venue_and_nowhere_else() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap};
    let case = LedgerCase::new("ledger-venue-scope");
    let recording = recording_of(&case, case.metal(7), 3);
    let refusal = Failure::named("Error::Invalid", "this venue's pipeline is refused");

    // One venue refuses; the other runs the same case exactly.
    let mut refusing = StubSide::new(words(&[7]))
        .on("Woven Vulkan")
        .refusing("texture", refusal);
    let refused = replay_against(&case, &mut refusing, &recording).unwrap();
    assert_eq!(refused.verdict.word(), "refused");
    let mut elsewhere = StubSide::new(words(&[7])).on("llvmpipe (LLVM 19.1.7, 128 bits)");
    let exact = replay_against(&case, &mut elsewhere, &recording).unwrap();
    assert_eq!(exact.verdict.word(), "exact");

    let Verdict::Refused { at, .. } = &refused.verdict else {
        panic!("{:?}", refused.verdict);
    };
    let (site, answer) = at[0].split_once(": ").unwrap();
    let row = KnownGap {
        case: case.name().to_owned(),
        venue: "woven".to_owned(),
        expects: Expects::Refused,
        site: site.to_owned(),
        answer: answer.to_owned(),
        waiting_on: "the venue's own structural gap, written down for this test alone".to_owned(),
    };
    let listed = vec![row.clone()];

    // On the venue it names, the row covers the refusal and the run may exit 0.
    assert_eq!(against(std::slice::from_ref(&refused), &listed), Vec::new());
    // On the other venue, the row is not held at all — neither direction — so a run there is clean
    // rather than failing because another venue's gap is written down.
    assert_eq!(against(std::slice::from_ref(&exact), &listed), Vec::new());

    // BOTH directions on the venue it names. The row must not become a way to silence a venue, so
    // a run on `Woven Vulkan` that stops refusing fails and names the gap the row waited on.
    let mut fixed = StubSide::new(words(&[7])).on("Woven Vulkan");
    let now_exact = replay_against(&case, &mut fixed, &recording).unwrap();
    assert_eq!(now_exact.verdict.word(), "exact");
    let found = against(std::slice::from_ref(&now_exact), &listed);
    let [Expectation::NoLongerHeld { gap, venue, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(gap.venue, "woven");
    assert_eq!(venue, "Woven Vulkan");

    // And the other direction on the venue it does not name: the refusal appearing there is a new
    // gap, because this row says nothing about that venue.
    let mut other = StubSide::new(words(&[7]))
        .on("llvmpipe (LLVM 19.1.7, 128 bits)")
        .refusing(
            "texture",
            Failure::named("Error::Invalid", "this venue's pipeline is refused"),
        );
    let refused_elsewhere = replay_against(&case, &mut other, &recording).unwrap();
    let found = against(std::slice::from_ref(&refused_elsewhere), &listed);
    assert!(
        matches!(found.as_slice(), [Expectation::Unlisted { .. }]),
        "{found:?}"
    );

    // A row naming no venue is the STRONGER claim, not the looser one: it is then held on every
    // venue the run selected the case on, so the venue that does not refuse fails it.
    let mut global = listed.clone();
    global[0].venue = crate::known_gaps::EVERY_VENUE.to_owned();
    let rows = vec![refused.clone(), exact.clone()];
    let found = against(&rows, &global);
    let [Expectation::NoLongerHeld { venue, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(venue, "llvmpipe (LLVM 19.1.7, 128 bits)");

    // A venue pattern that matches nothing holds the row nowhere, so its gap reads as unlisted and
    // the run fails: a typo is loud rather than silent.
    let mut typo = listed.clone();
    typo[0].venue = "wovenn".to_owned();
    let found = against(std::slice::from_ref(&refused), &typo);
    assert!(
        matches!(found.as_slice(), [Expectation::Unlisted { .. }]),
        "{found:?}"
    );
}

/// A divergence is a ledger row of its own, held in **both** directions, and it is still printed
/// and still counted as `Divergent`.
///
/// The gap this closes: the ledger covered refusals alone, so a known product bug that shows as a
/// difference rather than as a typed error had nowhere to live and made the whole-set replay exit
/// non-zero with no entry possible.
#[test]
fn a_divergence_row_is_held_in_both_directions() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap, EVERY_VENUE};
    let case = LedgerCase::new("ledger-divergence");
    let recording = recording_of(&case, case.metal(7), 3);

    let mut moved = StubSide::new(words(&[9]));
    let diverged = replay_against(&case, &mut moved, &recording).unwrap();
    // The ledger changes no verdict: the row is still `Divergent` and still non-compliant, so it
    // is still printed and still counted in the suite's own numbers.
    assert_eq!(diverged.verdict.word(), "divergent");
    assert!(!diverged.verdict.is_compliant());
    let Verdict::Divergent { found, .. } = &diverged.verdict else {
        panic!("{:?}", diverged.verdict);
    };
    let [divergence] = found.as_slice() else {
        panic!("{found:?}");
    };
    // The row carries our answer and Metal's, because the leaf fact that moved names both.
    let answer = divergence.kind.to_string();
    assert!(answer.contains("Metal 7"), "{answer}");
    assert!(answer.contains("ours 9"), "{answer}");

    // Unlisted, a divergence fails the run, and the report says which verdict it was.
    let found = against(std::slice::from_ref(&diverged), &[]);
    let [unlisted @ Expectation::Unlisted { expects, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(*expects, Expects::Divergent);
    assert!(unlisted.to_string().contains("divergent"), "{unlisted}");

    let listed = vec![KnownGap {
        case: case.name().to_owned(),
        venue: EVERY_VENUE.to_owned(),
        expects: Expects::Divergent,
        site: divergence.path.clone(),
        answer: answer.clone(),
        waiting_on: "a difference this test writes down on purpose, to prove the row is held"
            .to_owned(),
    }];
    assert_eq!(
        against(std::slice::from_ref(&diverged), &listed),
        Vec::new()
    );

    // The answer is part of the row's identity, so a difference that moved to another value is a
    // new gap rather than this one.
    let mut again = StubSide::new(words(&[8]));
    let moved_again = replay_against(&case, &mut again, &recording).unwrap();
    let found = against(std::slice::from_ref(&moved_again), &listed);
    assert_eq!(found.len(), 2, "{found:?}");

    // The direction that keeps the file from rotting, for a divergence as for a refusal: a run
    // that no longer diverges fails and names the gap the row was waiting on.
    let mut fixed = StubSide::new(words(&[7]));
    let exact = replay_against(&case, &mut fixed, &recording).unwrap();
    assert_eq!(exact.verdict.word(), "exact");
    let found = against(std::slice::from_ref(&exact), &listed);
    let [gone @ Expectation::NoLongerHeld { gap, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert!(gap.waiting_on.contains("on purpose"), "{gap:?}");
    let printed = gone.to_string();
    assert!(printed.contains("no longer diverges at"), "{printed}");
    assert!(printed.contains("drop the row"), "{printed}");
}

/// A row may list more than one answer at its site, with ` | ` between them, for a venue whose
/// hosts answer the site differently by a property its description does not state: llvmpipe of
/// one Mesa and LLVM stores the `x3` sites of `fetch-ordered-*-srgb` at 6,304 elements on one
/// x86-64 AVX-512 host and at 6,496 on others. The row covers each answer it lists and no other,
/// and is held while the run answers any of them; a row of one answer is held as before.
#[test]
fn a_ledger_row_of_two_answers_covers_either_and_no_third() {
    use crate::known_gaps::{against, parse, Expectation, Now};
    let case = LedgerCase::new("ledger-two-answers");
    let recording = recording_of(&case, case.metal(7), 3);
    let answering = |ours: u32| {
        let mut side = StubSide::new(words(&[ours]));
        let row = replay_against(&case, &mut side, &recording).unwrap();
        let found = against(std::slice::from_ref(&row), &[]);
        let [Expectation::Unlisted { site, answer, .. }] = found.as_slice() else {
            panic!("{found:?}");
        };
        (row, site.clone(), answer.clone())
    };
    let (nine, site, first) = answering(9);
    let (eight, at, second) = answering(8);
    let (six, _, third) = answering(6);
    assert_eq!(at, site);
    assert!(first != second && second != third && first != third);
    let row = |answers: &str| {
        parse(&format!(
            "{}\t*\tdivergent\t{site}\t{answers}\ta difference this test writes down on purpose\n",
            case.name()
        ))
        .unwrap()
    };

    // Either listed answer is the row's, so neither run is a surprise.
    let two = row(&format!("{first} | {second}"));
    assert_eq!(two.len(), 1, "{two:?}");
    assert_eq!(against(std::slice::from_ref(&nine), &two), Vec::new());
    assert_eq!(against(std::slice::from_ref(&eight), &two), Vec::new());

    // A third answer is a new gap, and the row, none of whose answers the run held, looks fixed.
    let found = against(std::slice::from_ref(&six), &two);
    assert!(
        matches!(
            found.as_slice(),
            [
                Expectation::Unlisted { answer, listed: Some(_), .. },
                Expectation::NoLongerHeld { now: Now::Differs, .. },
            ] if *answer == third
        ),
        "{found:?}"
    );
    // A run that no longer diverges reads the row as fixed, whichever answer it listed.
    let mut fixed = StubSide::new(words(&[7]));
    let exact = replay_against(&case, &mut fixed, &recording).unwrap();
    let found = against(std::slice::from_ref(&exact), &two);
    assert!(
        matches!(
            found.as_slice(),
            [Expectation::NoLongerHeld {
                now: Now::Matches,
                ..
            }]
        ),
        "{found:?}"
    );

    // A row of one answer covers that answer alone, in both directions, as before.
    let one = row(&first);
    assert_eq!(against(std::slice::from_ref(&nine), &one), Vec::new());
    let found = against(std::slice::from_ref(&eight), &one);
    assert!(
        matches!(
            found.as_slice(),
            [
                Expectation::Unlisted { answer, .. },
                Expectation::NoLongerHeld { now: Now::Differs, .. },
            ] if *answer == second
        ),
        "{found:?}"
    );
}

/// A driver that reads a site from bytes nothing wrote answers it otherwise in every run. Its row
/// covers whatever stands there beside Metal's value, and no other value of Metal's; it dies the day
/// the driver reads the right bytes; and only a driver's fault on a named device is written so.
#[test]
fn a_row_of_bytes_nothing_wrote_covers_any_of_them_and_dies_with_the_fault() {
    use crate::known_gaps::{against, parse, Expectation, Now, BYTES_NOTHING_WROTE};
    let case = LedgerCase::new("ledger-unwritten-bytes");
    let recording = recording_of(&case, case.metal(7), 3);
    let answering = |ours: u32| {
        let mut side = StubSide::new(words(&[ours]));
        let mut row = replay_against(&case, &mut side, &recording).unwrap();
        row.venue = venue_named("a card");
        row
    };
    let zero = answering(0);
    let found = against(std::slice::from_ref(&zero), &[]);
    let [Expectation::Unlisted { site, answer, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    let (metals, _) = answer.rsplit_once("ours ").unwrap();
    let rows = |venue: &str, expects: &str, answer: &str, gap: &str| {
        let name = case.name();
        parse(&format!(
            "{name}\t{venue}\t{expects}\t{site}\t{answer}\t{gap}\n"
        ))
    };
    let unwritten = format!("{metals}{BYTES_NOTHING_WROTE}");
    let gap = "The driver's fault: it reads this level from other bytes than were written";
    let row = rows("a card", "divergent", &unwritten, gap).unwrap();
    for ours in [0, 9, u32::MAX] {
        assert_eq!(against(&[answering(ours)], &row), Vec::new(), "{ours}");
    }
    // Nor may `repeat` hold one run's bytes against another's there, as it does at any other row's site.
    assert!(row[0].answer_may_change());
    let named = rows("a card", "divergent", answer, gap).unwrap();
    assert!(!named[0].answer_may_change());

    // The right bytes: the row must go.
    let found = against(&[answering(7)], &row);
    assert!(
        matches!(
            found.as_slice(),
            [Expectation::NoLongerHeld {
                now: Now::Matches,
                ..
            }]
        ),
        "{found:?}"
    );
    // Another value of Metal's is another gap, and the row is not the run's.
    let other = unwritten.replacen("Metal 7", "Metal 8", 1);
    assert_ne!(other, unwritten);
    let row = rows("a card", "divergent", &other, gap).unwrap();
    assert_eq!(against(std::slice::from_ref(&zero), &row).len(), 2);

    let twice = format!("{unwritten} | {unwritten}");
    for (venue, expects, answer, gap) in [
        ("*", "divergent", unwritten.as_str(), gap),
        ("a card", "refused", unwritten.as_str(), gap),
        ("a card", "divergent", BYTES_NOTHING_WROTE, gap),
        ("a card", "divergent", unwritten.as_str(), "a gap of ours"),
        ("a card", "divergent", twice.as_str(), gap),
    ] {
        let why = rows(venue, expects, answer, gap).unwrap_err();
        assert!(why.contains("stands for our value"), "{why}");
    }
}

/// The refusal of a stage past the stage bound names a weight every translator change may move: its row
/// holds it at each weight, and holds no other refusal; a row that names a weight holds none.
#[test]
fn a_row_of_a_stage_past_the_bound_holds_it_at_every_weight() {
    use crate::known_gaps::{against, parse, Expectation};
    let case = LedgerCase::new("ledger-stage-weight");
    let recording = recording_of(&case, case.metal(7), 3);
    let refused = |why: &str| {
        let mut side = StubSide::new(words(&[7]))
            .refusing("texture", Failure::named("Error::Unsupported", why));
        replay_against(&case, &mut side, &recording).unwrap()
    };
    let heavy =
        |weight: &str| format!("a stage of entry weight {weight} past the stage bound is not made");
    let first = refused(&heavy("262149"));
    let found = against(std::slice::from_ref(&first), &[]);
    let [Expectation::Unlisted { site, answer, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert!(answer.contains(&heavy("N")), "{answer}");
    let rows = |answer: &str| {
        let name = case.name();
        parse(&format!(
            "{name}\t*\trefused\t{site}\t{answer}\ta gap of ours\n"
        ))
        .unwrap()
    };
    let row = rows(answer);
    for weight in ["262149", "262142", "7"] {
        assert_eq!(
            against(&[refused(&heavy(weight))], &row),
            Vec::new(),
            "{weight}"
        );
    }
    for other in [
        "a stage of entry weight past the stage bound is not made",
        "no helper is set",
    ] {
        assert_eq!(against(&[refused(other)], &row).len(), 2, "{other}");
    }
    let named = rows(&answer.replace(&heavy("N"), &heavy("262149")));
    assert_eq!(against(&[first], &named).len(), 2);
}

/// A divergence never launders a refusal of the same case: the verdict carries both, and the
/// ledger holds a refusal row against a case that also diverges.
///
/// Without this the refusal would vanish from the verdict — `Divergent` is the more severe of the
/// two and used to be the only thing reported — so its row would read as "no longer refused" and
/// somebody would drop a row whose gap was still there.
#[test]
fn a_divergence_does_not_launder_a_refusal_of_the_same_case() {
    use crate::known_gaps::{against, Expects, KnownGap, EVERY_VENUE};
    let case = LedgerCase::new("ledger-both");
    let recording = recording_of(&case, case.metal(7), 3);
    let mut side = StubSide::new(words(&[9])).refusing(
        "texture",
        Failure::named("Error::Invalid", "the texture was refused"),
    );
    let both = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, refused } = &both.verdict else {
        panic!("{:?}", both.verdict);
    };
    assert_eq!(found.len(), 1, "{found:?}");
    // The refusal is reported, not swallowed by the divergence.
    assert_eq!(refused.len(), 1, "{refused:?}");
    let printed = both.verdict.to_string();
    assert!(printed.contains("and refused case/texture"), "{printed}");

    let (site, answer) = refused[0].split_once(": ").unwrap();
    let rows = vec![
        KnownGap {
            case: case.name().to_owned(),
            venue: EVERY_VENUE.to_owned(),
            expects: Expects::Refused,
            site: site.to_owned(),
            answer: answer.to_owned(),
            waiting_on: "a refusal of this test's own, beside a divergence of the same case"
                .to_owned(),
        },
        KnownGap {
            case: case.name().to_owned(),
            venue: EVERY_VENUE.to_owned(),
            expects: Expects::Divergent,
            site: found[0].path.clone(),
            answer: found[0].kind.to_string(),
            waiting_on: "a divergence of this test's own, beside a refusal of the same case"
                .to_owned(),
        },
    ];
    // Both rows are held, so a case holding both gaps can reach exit 0 — and neither row can go
    // unchecked behind the other.
    assert_eq!(against(std::slice::from_ref(&both), &rows), Vec::new());

    // Drop the refusal from the run and its row fails, although the divergence is still there.
    let mut only_moved = StubSide::new(words(&[9]));
    let diverged = replay_against(&case, &mut only_moved, &recording).unwrap();
    let found = against(std::slice::from_ref(&diverged), &rows);
    let [crate::known_gaps::Expectation::NoLongerHeld { gap, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(gap.expects, Expects::Refused);
}

/// A site the venue honestly lacks is the **venue's** gap at that site, not a refusal of ours, and
/// the rest of the case still compares.
///
/// The gap this closes: the `lacks-feature` verdict came from the case **stopping**, so a case
/// that carried on past a call the device cannot take had that site read as a refusal of ours —
/// the one thing the verdict exists to prevent. It is per site now, and a divergence anywhere else
/// in the same case still fails, which is what makes it safe to be compliant.
#[test]
fn a_site_the_venue_lacks_is_the_venues_gap_and_not_a_refusal() {
    use metal2vulkan::error::{Capability, Feature, Unsupported};
    let case = LedgerCase::new("ledger-device-gap");
    let recording = recording_of(&case, case.metal(7), 3);
    // A typed refusal naming capabilities a device could enable: the device's own gap.
    let lacking = Failure::of_translation(&metal2vulkan::error::Error::Unsupported(
        Unsupported::needs_any_of(
            Feature::Format,
            vec![vec![Capability::Feature(
                metal2vulkan::device::VkFeature::ShaderStorageImageMultisample,
            )]],
        ),
    ));
    assert!(lacking.lacks.is_some(), "{lacking:?}");

    let mut side = StubSide::new(words(&[7])).refusing("texture", lacking);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "lacks-feature");
    assert!(replayed.verdict.is_compliant());
    let printed = replayed.verdict.to_string();
    assert!(printed.contains("case/texture"), "{printed}");
    assert!(printed.contains("the venue lacks"), "{printed}");
    // The venue's own gap is never a ledger row, in either direction: it is not a bug of ours.
    assert_eq!(
        crate::known_gaps::against(std::slice::from_ref(&replayed), &[]),
        Vec::new()
    );

    // The rest of the case still compares: a difference elsewhere in the same run still fails.
    let lacking = Failure::of_translation(&metal2vulkan::error::Error::Unsupported(
        Unsupported::needs_any_of(
            Feature::Format,
            vec![vec![Capability::Feature(
                metal2vulkan::device::VkFeature::ShaderStorageImageMultisample,
            )]],
        ),
    ));
    let mut moved = StubSide::new(words(&[9])).refusing("texture", lacking);
    let replayed = replay_against(&case, &mut moved, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "divergent");
    assert!(!replayed.verdict.is_compliant());

    // And a refusal that is ours to answer for is still ours: the same site, a typed error the
    // device could not have enabled away, reads as `refused`.
    let ours = Failure::of_translation(&metal2vulkan::error::Error::Unsupported(
        Unsupported::not_implemented(Feature::Format),
    ));
    assert!(ours.lacks.is_none(), "{ours:?}");
    let mut unbuilt = StubSide::new(words(&[7])).refusing("texture", ours);
    let replayed = replay_against(&case, &mut unbuilt, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "refused");
}

/// A run that stops at a typed refusal reports that error, not a call that never answered:
/// `cost` and `times` print and record the line [`Abort::stopped`] makes. A failure outside the
/// runtime's typed errors still reads as a call that did not answer, and the venue's own gap as
/// what it lacks.
#[test]
fn a_run_stopped_at_a_typed_refusal_reports_the_error() {
    use metal2vulkan::error::{Feature, Unsupported};
    let at = "MTLPixelFormatRGB10A8_2P/Type2D/makes-texture".to_owned();
    let error =
        metal2vulkan::error::Error::Unsupported(Unsupported::not_implemented(Feature::Format));
    let refused = Abort {
        at: at.clone(),
        failure: Failure::of_translation(&error),
    };
    assert_eq!(refused.stopped(), format!("refused {error}, at {at}"));
    assert!(
        refused.stopped().contains("NotImplemented"),
        "{}",
        refused.stopped()
    );
    // The same through the annotation a program's interpreter adds.
    let stepped = Abort {
        at: at.clone(),
        failure: Failure::of_translation(&error).at_step(3),
    };
    assert_eq!(stepped.stopped(), refused.stopped());
    let untyped = Abort {
        at: at.clone(),
        failure: Failure::named("NoSuchBarrierScope", "0x9: no such bits"),
    };
    assert_eq!(untyped.stopped(), format!("a call did not answer, at {at}"));
    let mut lacking = Failure::of_translation(&error);
    lacking.lacks = Some("the device enables no such capability".to_owned());
    let lacks = Abort {
        at: at.clone(),
        failure: lacking,
    };
    assert_eq!(
        lacks.stopped(),
        format!("the device enables no such capability, at {at}")
    );
}

#[test]
fn an_allowance_no_site_needed_is_counted_and_named_rather_than_silently_kept() {
    // The hole this closes: the up-front check over a case's allowances has to exempt a degrade
    // notice the run did not announce, because a notice is announced once per device per kind. So
    // a case could name a tolerance that fires on no venue, naming a notice no venue announces,
    // and every run would read green with nobody told. Two allowances of exactly this shape were
    // written and deleted by hand in this round.
    let mut case = WordsCase::new("words", 2);
    case.allowances = vec![
        // A tolerance nothing needs, for a notice nothing announces: speculation.
        Allowance::new(
            "case/output",
            Loosening::Absolute(8.0),
            Justification::notice(Degradation::DeviceArithmetic),
        ),
        // A tolerance nothing needs, for a notice the run did announce: not speculation, just
        // unused on this row.
        Allowance::new(
            "case/output",
            Loosening::Absolute(8.0),
            Justification::notice(Degradation::GradFromBias),
        ),
    ];
    let bytes = words(&[1, 2]);
    // The notice the second allowance names is announced, so it is justified; the run is
    // byte-identical, so neither allowance fires.
    let announced = [Degradation::GradFromBias.code()];
    let recording = recording_of(
        &case,
        case.transcript(bytes.clone(), "Completed", &announced),
        3,
    );
    let mut side = StubSide::new(bytes).announcing(&[Degradation::GradFromBias]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();

    // Report-only: the run is still exact, and still compliant.
    assert_eq!(replayed.verdict, Verdict::Exact, "{}", replayed.verdict);
    assert_eq!(replayed.allowances.named, 2);
    assert_eq!(replayed.allowances.fired(), 0);
    assert_eq!(
        replayed.allowances.unfired.len(),
        2,
        "{:?}",
        replayed.allowances.unfired
    );

    let mut report = Report::new();
    report.add(replayed);
    assert!(report.is_compliant());
    assert_eq!(report.allowance_counts(), (2, 2));
    assert_eq!(report.unfired_everywhere().len(), 2);
    // Only the one nothing justifies is called out as a tolerance no run has checked.
    let unchecked = report.unchecked_everywhere();
    assert_eq!(unchecked.len(), 1, "{unchecked:?}");
    assert_eq!(
        unchecked[0].1.justified_by,
        Justification::notice(Degradation::DeviceArithmetic).describe()
    );
    let rendered = report.render();
    assert!(
        rendered.contains("2 named, 0 fired, 2 never fired"),
        "{rendered}"
    );
    assert!(
        rendered.contains(Degradation::DeviceArithmetic.code()),
        "{rendered}"
    );
    assert!(
        rendered.contains(": 0 of 1 used, the first at case/"),
        "{rendered}"
    );
}

#[test]
fn an_allowance_that_fires_is_not_counted_as_unfired() {
    // The other half of the guard: a tolerance the run needs must not show up in the unfired
    // count, or the count would say "nobody checked this" of the one allowance a run did check.
    let mut case = WordsCase::new("words", 2);
    case.allowances = vec![
        Allowance::new(
            "case/output",
            Loosening::Absolute(8.0),
            Justification::notice(Degradation::DeviceArithmetic),
        ),
        // The notice site differs too, because the device announced what the tolerance names and
        // Metal announces nothing. That allowance fires as well, which is the point: both are
        // claims the run used.
        crate::replay::notice_allowance(Degradation::DeviceArithmetic.code()),
    ];
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    // One word differs by 7, inside the allowance, and the notice it names is announced.
    let mut side = StubSide::new(words(&[1, 9])).announcing(&[Degradation::DeviceArithmetic]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert!(
        matches!(replayed.verdict, Verdict::Announced { .. }),
        "{}",
        replayed.verdict
    );
    assert_eq!(replayed.allowances.fired(), 2);
    assert!(
        replayed.allowances.unfired.is_empty(),
        "{:?}",
        replayed.allowances.unfired
    );
    let mut report = Report::new();
    report.add(replayed);
    assert!(report.unfired_everywhere().is_empty());
    let rendered = report.render();
    assert!(rendered.contains("2 named, 2 fired, 0 never fired"));
    // How much of the bound of 8 the run used stands beside it.
    let used = format!(
        "Absolute(8.0) by {}: 1 of 1 used, at most 7",
        Justification::notice(Degradation::DeviceArithmetic).describe()
    );
    assert!(rendered.contains(&used), "{rendered}");
}

#[test]
fn metal_on_this_chip_answers_the_two_plane_blits_exactly_as_the_probes_printed_them() {
    // Two rows lost their Metal leg to a reason that named the wrong thing: `NO_PUBLIC_CALL` said
    // the two-plane extended-range formats are Apple's private ones, so Metal had no public call
    // for them. The fill is private; the format is not. Both rows now record on Metal, and this
    // holds the committed recordings to the tables the probes printed — so the conversion is
    // checked rather than asserted, and a Metal that starts answering differently shows up here
    // instead of in a quiet re-record.
    let held = |case: &dyn Case, carried: &Transcript| {
        let recorded = crate::recording::read(case.name())
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        let answer = recorded
            .answer()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        assert_eq!(
            answer.provenance,
            Provenance::MetalRun,
            "{}: the case records on Metal now",
            case.name()
        );
        let taken = answer
            .deterministic()
            .unwrap_or_else(|| panic!("{}: one outcome", case.name()));
        // Field by field, through the suite's own comparison: a difference names the site.
        let found = compare(carried, taken, &[], Offered::notices(&[]));
        // The first few sites, not the whole comparison: a difference has to read on one screen.
        assert!(
            found.is_exact(),
            "{}: Metal's recorded answer is not the probe's table:\n  {}",
            case.name(),
            found
                .divergences
                .iter()
                .take(4)
                .map(|divergence| divergence.to_string())
                .collect::<Vec<String>>()
                .join("\n  ")
        );
    };

    let heap_blits = crate::cases::two_plane_heap_blits::heap_blits();
    let (runs, carried) = heap_blits.carried_from_the_m4().unwrap();
    assert_eq!(runs, 6, "the probe's runs behind the carried digests");
    held(&heap_blits, &carried);

    let announced = crate::cases::two_plane_copies::announced_row_blits();
    let printed = announced.printed_by_the_probe().unwrap();
    held(&announced, &printed);
    // And the case that still carries, still carries: its reason is the fill, not the format.
    let fills = crate::cases::two_plane_copies::row_blits();
    assert!(
        matches!(
            fills.metal_source(),
            MetalSource::Carried {
                re_record: ReRecord::Forbidden { reason },
                ..
            } if reason.contains("fillTexture:") && !reason.contains("formats are Apple's private")
        ),
        "{:?}",
        fills.metal_source()
    );
}

/// A case whose Metal leg does not come back: the shape there was no verdict for.
///
/// `pass`'s call answers on our side, which is what the row pins; `answers` makes it answer
/// instead, which is the break the verdict has to survive.
struct DiedOnMetal {
    /// Whether our side answers the call rather than refusing it.
    answers: bool,
}

/// The call the probe died in, as the case names its site.
const DIED_AT: &str = "the-call";

/// What the probe saw, in its own words.
const DIED_SAYS: &str = "Metal's process went away inside the call and never came back";

impl DiedOnMetal {
    /// The transcript the case states by hand: the inputs, and the call Metal never returned
    /// from.
    fn stated(&self) -> Transcript {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs().unwrap()));
        sites.value(DIED_AT, Value::Nothing(Negative::NeverReturned));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        sites.finish()
    }
}

impl Case for DiedOnMetal {
    fn name(&self) -> &'static str {
        "died-on-metal"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::did_not_return("the suite's own tests", DIED_AT, DIED_SAYS)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes("buffer:0", &[0u8; 4])])
    }

    fn carried_transcript(&self) -> Result<Option<(u32, Transcript)>, String> {
        Ok(Some((1, self.stated())))
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        if self.answers {
            // We came back from the call Metal did not: the divergence the row exists to catch.
            let _ = made(sites, DIED_AT, side.zeroed_buffer(4))?;
            return Ok(());
        }
        sites.push(Node::leaf(
            DIED_AT,
            Observed::value(Failure::named("Unsupported", "this call is not built").recorded()),
        ));
        Ok(())
    }
}

#[test]
fn a_call_metal_did_not_return_from_is_its_own_verdict() {
    // A row that ends Metal's process has nothing to carry, so it is not recorded-only material
    // and needs a verdict of its own. `Exact`
    // would claim a value matched where Metal produced none; `Divergent` would claim a behaviour
    // of Metal's to differ from; `Refused` is for a call plain Metal answered, and counting it
    // there would bury a real gap of ours among rows that are not one.
    let case = DiedOnMetal { answers: false };
    let (runs, stated) = case.carried_transcript().unwrap().unwrap();
    let recording = Recording::new(
        case.name(),
        Vec::new(),
        vec![crate::record::never_returned(
            "the suite's own tests",
            DIED_AT,
            "the probe's device",
            runs,
            stated,
        )],
    );
    let mut side = StubSide::new(Vec::new());
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::MetalNeverReturned { at, justified } = &replayed.verdict else {
        panic!("{}", replayed.verdict);
    };
    assert_eq!(at.len(), 1, "{at:?}");
    assert!(at[0].starts_with(&format!("case/{DIED_AT}: ")), "{at:?}");
    assert!(justified.is_empty(), "{justified:?}");

    // Counted like the others, and it does not loosen compliance: it is a distinct word in the
    // report, not a quiet pass hidden inside "exact".
    let mut report = Report::new();
    report.add(replayed);
    assert_eq!(report.counts().get("never-returned"), Some(&1));
    assert_eq!(report.counts().get("exact"), None);
    assert!(report.is_compliant());
    let rendered = report.render();
    assert!(rendered.contains("never-returned"), "{rendered}");
    assert!(
        rendered.contains("Metal did not return from the call, and we refused it"),
        "{rendered}"
    );

    // No allowance can reach it: a case that loosens the site whole still gets this verdict and
    // not `announced`, so the row cannot be dressed up as a justified difference.
    let unchecked = vec![Allowance::new(
        format!("case/{DIED_AT}"),
        Loosening::Unchecked,
        Justification::accepted(accepted_differences()[0].clone()),
    )];
    let found = compare(
        &case.stated(),
        &{
            let mut side = StubSide::new(Vec::new());
            replay_against(&case, &mut side, &recording).unwrap().ours
        },
        &unchecked,
        Offered::notices(&[]),
    );
    assert_eq!(found.never_returned.len(), 1, "{found:?}");
    assert!(found.announced.is_empty(), "{found:?}");
}

#[test]
fn answering_where_metal_did_not_return_is_divergent() {
    // The other half, and the reason the verdict is a mechanism and not a label: the one fact the
    // row holds is that *we* refuse where Metal went away. Answering instead has to fail.
    let case = DiedOnMetal { answers: true };
    let (runs, stated) = DiedOnMetal { answers: false }
        .carried_transcript()
        .unwrap()
        .unwrap();
    let recording = Recording::new(
        case.name(),
        Vec::new(),
        vec![crate::record::never_returned(
            "the suite's own tests",
            DIED_AT,
            "the probe's device",
            runs,
            stated,
        )],
    );
    let mut side = StubSide::new(Vec::new());
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("{}", replayed.verdict);
    };
    assert!(
        found.iter().any(|divergence| matches!(
            divergence.kind,
            DivergenceKind::AnsweredWhereMetalDidNotReturn { .. }
        )),
        "{found:?}"
    );
    assert!(!replayed.verdict.is_compliant());
}

#[test]
fn record_mode_refuses_a_row_metal_does_not_return_from() {
    // It may never be produced by running the shape: making the call is what ends Metal's
    // process. `forbidden` carries the probe's own words, so `record` refuses before anything is
    // encoded, on a host with no Metal as on this one.
    let case = DiedOnMetal { answers: false };
    assert_eq!(case.metal_source().forbidden(), Some(DIED_SAYS));
    let mut side = StubSide::new(Vec::new());
    let refused = record(&case, &mut side, 1, Validated::NotRun);
    assert_eq!(
        refused,
        Err(RecordError::Forbidden {
            case: case.name().to_owned(),
            reason: DIED_SAYS.to_owned(),
        }),
        "{refused:?}"
    );
    // And the answer that is written instead says so in the file: the provenance names the call,
    // and Metal's API validation was never asked either.
    let answer = crate::record::never_returned(
        "the suite's own tests",
        DIED_AT,
        "the probe's device",
        1,
        case.stated(),
    );
    assert_eq!(answer.provenance.never_returned_from(), Some(DIED_AT));
    assert_eq!(answer.provenance.measured_elsewhere(), None);
    assert_eq!(answer.validated, Validated::NotRun);
}

#[test]
fn the_report_says_how_many_answers_came_from_another_chip() {
    // 53 recordings carried an Apple M4's values and `conformance cases` showed it only through a
    // `Debug` print, so a run could read entirely green while a fifth of its answers came from a
    // machine that is gone. The suite's own rule is that a recording of another oracle is stale;
    // a carried table is the one place that rule is relaxed, so the relaxation has to be counted
    // where a reader of the report sees it.
    use crate::recording::APPLE_M4;
    let carried = |case: &dyn Case, chip: &str| {
        let bytes = words(&[1, 2]);
        let transcript = WordsCase::new(case.name(), 2).transcript(bytes, "Completed", &[]);
        Recording::new(
            case.name(),
            Vec::new(),
            vec![RecordedAnswer {
                key: crate::recording::OracleKey::current(),
                provenance: Provenance::Carried {
                    from: "a probe this tree holds".to_owned(),
                    measured_on: chip.to_owned(),
                },
                device: "the probe's device".to_owned(),
                runs: 1,
                outcomes: vec![Outcome {
                    runs: 1,
                    transcript,
                }],
                validated: Validated::NotRun,
            }],
        )
    };
    let mut elsewhere = WordsCase::new("from-the-m4", 2);
    elsewhere.source = MetalSource::carried("a probe this tree holds").measured_on(APPLE_M4);
    let mut here = WordsCase::new("from-the-oracle", 2);
    here.source = MetalSource::carried("a probe this tree holds");

    let mut report = Report::new();
    let mut side = StubSide::new(words(&[1, 2]));
    let far = replay_against(&elsewhere, &mut side, &carried(&elsewhere, APPLE_M4)).unwrap();
    assert_eq!(far.verdict, Verdict::Exact, "{}", far.verdict);
    assert_eq!(far.measured_on.as_deref(), Some(APPLE_M4));
    report.add(far);
    let mut side = StubSide::new(words(&[1, 2]));
    let near = replay_against(
        &here,
        &mut side,
        &carried(&here, crate::recording::ORACLE_CHIP),
    )
    .unwrap();
    // An answer taken on the oracle names no other chip: the count is of the relaxation, not of
    // every carried row.
    assert_eq!(near.measured_on, None);
    report.add(near);

    assert_eq!(
        report.carried_from_another_chip(),
        [(APPLE_M4, 1)].into_iter().collect()
    );
    let rendered = report.render();
    assert!(rendered.contains("carried from another chip"), "{rendered}");
    assert!(
        rendered.contains(&format!("1 row(s) answered from {APPLE_M4}")),
        "{rendered}"
    );
    // The rows are still compliant: a carried answer from another chip is weaker evidence, not a
    // failure. Counting it is the whole mechanism.
    assert!(report.is_compliant());
}

/// The runtime side states each field of a case's pipeline as that field and no other: the format
/// of depth is not stencil's, an attachment sits at its own index, and each blend factor and
/// operation is its own. That none is forgotten is the compiler's to say: `rt_side::fields` and
/// the Metal side's `render_descriptor_from` take each description apart without a `..`.
#[test]
fn the_runtime_side_states_each_field_as_itself() {
    use crate::render::{
        Blend, ColorState, PrivateState, RenderPipelineSpec, StageFunction, TessellationState,
        VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
    };
    use crate::rt_side::fields::pipeline_fields;
    use metal2vulkan::metal::{
        BlendFactor, BlendOperation, ColorWriteMask, PixelFormat,
        TessellationControlPointIndexType, TessellationFactorStepFunction,
        TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding,
    };
    let blend = Blend {
        source_rgb: BlendFactor::SourceColor,
        destination_rgb: BlendFactor::DestinationAlpha,
        rgb: BlendOperation::ReverseSubtract,
        source_alpha: BlendFactor::OneMinusSourceAlpha,
        destination_alpha: BlendFactor::BlendColor,
        alpha: BlendOperation::Min,
    };
    let masked = ColorState::new(PixelFormat::R16Snorm).masked(ColorWriteMask::GREEN);
    // An unattached gap between two attachments.
    let colors = [
        Some(ColorState::new(PixelFormat::RGBA8Unorm)),
        None,
        Some(masked.blended(blend)),
    ];
    let vertex = StageFunction::named("v");
    let mut spec = RenderPipelineSpec::of(vertex, None, &colors);
    spec.depth_format = Some(PixelFormat::Depth32Float);
    spec.stencil_format = Some(PixelFormat::Stencil8);
    spec.vertex_layout = Some(VertexLayout {
        attributes: &[VertexAttribute {
            index: 3,
            format: VertexFormat::Float2,
            offset: 8,
            buffer: 5,
        }],
        layouts: &[VertexBufferLayout {
            index: 5,
            stride: VertexStride::Bytes(16),
            step: VertexStepFunction::PerInstance,
            rate: 2,
        }],
    });
    spec.tessellation = Some(
        TessellationState::new()
            .partitioned(TessellationPartitionMode::FractionalOdd)
            .stepping(TessellationFactorStepFunction::PerPatchAndPerInstance)
            .clamped_to(12)
            .indexed_by(TessellationControlPointIndexType::UInt16)
            .wound(Winding::CounterClockwise),
    );
    spec.private = PrivateState {
        sample_mask: Some(0b101),
        alpha_test: Some(4),
        logic_operation: Some(10),
        open_gl_mode: true,
        sample_coverage: Some(0.25_f32.to_bits()),
        sample_coverage_invert: true,
        depth_stencil_write_disabled: true,
        clip_distance_enable_mask: Some(3),
        point_coord_lower_left: true,
        point_size_output_vs: true,
        two_side: true,
        fragment_depth_compare_clamp_mask: Some(5),
    };

    let made = pipeline_fields(&spec).expect("three attachments of eight");
    assert_eq!(
        (made.depth_format, made.stencil_format),
        (Some(PixelFormat::Depth32Float), Some(PixelFormat::Stencil8))
    );
    let attached: Vec<_> = (made.color_attachments.iter())
        .map(|color| (color.as_ref()).map(|color| (color.pixel_format, color.write_mask)))
        .collect();
    let mut wanted = vec![None; 8];
    wanted[0] = Some((PixelFormat::RGBA8Unorm, ColorWriteMask::ALL));
    wanted[2] = Some((PixelFormat::R16Snorm, ColorWriteMask::GREEN));
    assert_eq!(attached, wanted);
    let color = made.color_attachments[2].as_ref().expect("color 2");
    assert!(color.blending_enabled);
    assert_eq!(
        (
            color.source_rgb_blend_factor,
            color.destination_rgb_blend_factor,
            color.source_alpha_blend_factor,
            color.destination_alpha_blend_factor,
        ),
        (
            blend.source_rgb,
            blend.destination_rgb,
            blend.source_alpha,
            blend.destination_alpha,
        )
    );
    assert_eq!(
        (color.rgb_blend_operation, color.alpha_blend_operation),
        (blend.rgb, blend.alpha)
    );
    let tessellation = made.tessellation.expect("the tessellation fields");
    assert_eq!(
        (
            tessellation.max_tessellation_factor,
            tessellation.partition_mode,
            tessellation.factor_step_function,
            tessellation.output_winding_order,
            tessellation.control_point_index_type,
        ),
        (
            12,
            TessellationPartitionMode::FractionalOdd,
            TessellationFactorStepFunction::PerPatchAndPerInstance,
            Winding::CounterClockwise,
            TessellationControlPointIndexType::UInt16,
        )
    );
    let vertex = made.vertex_descriptor.expect("vertex_descriptor");
    let attribute = &vertex.attributes[&3];
    assert_eq!(
        (attribute.format, attribute.offset, attribute.buffer_index),
        (VertexFormat::Float2, 8, 5)
    );
    let layout = &vertex.layouts[&5];
    assert_eq!(
        (layout.stride, layout.step_function, layout.step_rate),
        (Some(16), VertexStepFunction::PerInstance, 2)
    );

    let private = made.private;
    assert_eq!(private.sample_mask, 0b101);
    assert_eq!(
        (private.alpha_test_enabled, private.alpha_test_function),
        (true, 4)
    );
    assert_eq!(
        (private.logic_operation_enabled, private.logic_operation),
        (true, 10)
    );
    assert!(private.open_gl_mode_enabled);
    assert_eq!(private.sample_coverage.to_bits(), 0.25_f32.to_bits());
    assert_eq!(private.clip_distance_enable_mask, 3);
    assert!(private.sample_coverage_invert);
    assert!(private.depth_stencil_write_disabled);
    assert!(private.point_coord_lower_left);
    assert!(private.point_size_output_vs);
    assert!(private.two_side_enabled);
    assert_eq!(private.fragment_depth_compare_clamp_mask, 5);

    // A ninth colour attachment is refused rather than dropped.
    let nine = [Some(masked); 9];
    let past = RenderPipelineSpec::of(StageFunction::named("v"), None, &nine);
    assert!(pipeline_fields(&past).is_err(), "a ninth colour attachment");
}

/// A divergence that **is** a notice names the notice each side announced, and a known-gaps row
/// carries it.
///
/// The shape: our side announces a degrade notice where Metal announces nothing, and every other
/// field is bit-exact. The whole difference is the notice, so a row whose answer did not name it
/// would record a difference without saying what it was waiting on. The notices site used to print
/// "Metal recorded AnnouncedNothing, we observed a value", which names nothing a reader can act on.
///
/// It is a divergence and not a tolerance on purpose: a notice the case does not declare, outside
/// the device's native answers the suite declares for every case ([`crate::replay::NATIVE_NOTES`]),
/// is a difference nobody is accounting for.
#[test]
fn a_divergence_that_is_a_notice_names_the_notice_each_side_announced() {
    use crate::known_gaps::{against, Expectation, Expects, KnownGap};
    let case = WordsCase::new("ledger-notice-only", 2);
    // Metal announces nothing; the case names no tolerance.
    let recording = recording_of(&case, case.transcript(words(&[1, 2]), "Completed", &[]), 3);
    let code = Degradation::PixelSamplerScaling.code();

    let mut side = StubSide::new(words(&[1, 2]))
        .on("llvmpipe (LLVM 21.1.8, 128 bits)")
        .announcing(&[Degradation::PixelSamplerScaling]);
    let replayed = replay_against(&case, &mut side, &recording).unwrap();
    assert_eq!(replayed.verdict.word(), "divergent");
    let Verdict::Divergent { found, .. } = &replayed.verdict else {
        panic!("{:?}", replayed.verdict);
    };
    // The notice is the only difference: the two sites the notices record sit at.
    let set = found
        .iter()
        .find(|divergence| divergence.path.ends_with("/set"))
        .unwrap_or_else(|| panic!("{found:?}"));
    let answer = set.kind.to_string();
    // Metal's side of it, and ours, in the one line a row's answer field holds.
    assert!(answer.contains("AnnouncedNothing"), "{answer}");
    assert!(answer.contains(code), "{answer}");

    let rows: Vec<KnownGap> = found
        .iter()
        .map(|divergence| KnownGap {
            case: case.name().to_owned(),
            venue: "llvmpipe".to_owned(),
            expects: Expects::Divergent,
            site: divergence.path.clone(),
            answer: divergence.kind.to_string(),
            waiting_on: format!(
                "our side announces {code} on this venue where Metal announces nothing, with every \
                 other field bit-exact; the product's degrade note derives no tolerance, so this \
                 stays a difference until the notice goes"
            ),
        })
        .collect();
    assert_eq!(against(std::slice::from_ref(&replayed), &rows), Vec::new());

    // Both directions, as for any other row: the venue that does not announce it is clean, and the
    // day this venue stops announcing it the rows fail and must go.
    let mut elsewhere = StubSide::new(words(&[1, 2])).on("Apple M3 Max");
    let exact = replay_against(&case, &mut elsewhere, &recording).unwrap();
    assert_eq!(exact.verdict.word(), "exact");
    assert_eq!(against(std::slice::from_ref(&exact), &rows), Vec::new());

    let mut fixed = StubSide::new(words(&[1, 2])).on("llvmpipe (LLVM 21.1.8, 128 bits)");
    let gone = replay_against(&case, &mut fixed, &recording).unwrap();
    assert_eq!(gone.verdict.word(), "exact");
    let found = against(std::slice::from_ref(&gone), &rows);
    assert_eq!(found.len(), rows.len(), "{found:?}");
    assert!(
        found
            .iter()
            .all(|why| matches!(why, Expectation::NoLongerHeld { .. })),
        "{found:?}"
    );
}

/// Every case states the inputs its own recording's answers were taken from, and the cases that
/// no longer do are exactly the ones named here.
///
/// A case whose [`crate::case::Case::inputs`] no longer fingerprint to its recording's is
/// `Unrecorded` at replay. That verdict is this suite's bookkeeping, not Metal's answer, and it
/// names no cause: the case reads exactly as it reads when no one has recorded it at all. What
/// moves a fingerprint is a widening of a shared vocabulary -- a field on a texture request, a
/// step on a work list -- and it moves it for every family that states the widened thing, not
/// only for the family the widening was made for. Found through a replay, a restaled family is
/// one whole-set GPU run plus a name-by-name verdict diff away, and it still looks like a family
/// nobody has recorded.
///
/// This is the same fact with no device and no oracle: it reads the committed recordings and
/// names the case and the input whose fingerprint moved.
///
/// The cases that have moved are held as a **set**, through [`STALE`] and [`stale_set_diff`]: a
/// re-recording one without striking it from here fails too. All three state an unwritten buffer,
/// whose fingerprint was widened from the buffer's length alone to its length and its storage
/// mode after their answers were taken. Their Metal answers did not move; only the key did, so
/// what each needs is a re-record. The lengths behind the three recorded digests, recovered from
/// them, are 64, 4099 and 614400 bytes.
#[test]
fn every_cases_inputs_are_the_ones_its_recording_was_taken_from() {
    /// The cases whose committed answers were taken under an older input fingerprint.
    ///
    /// Empty, and it is meant to stay empty: a case here is a recording that no longer belongs to
    /// its case, which is a bug to fix rather than a row to keep. The three buffer-blit cases that
    /// were listed were fixed by writing a private buffer's storage word only where the storage is
    /// not private, which restored the bytes their recordings were taken from exactly, so nothing
    /// was re-recorded.
    const STALE: [&str; 0] = [];
    let mut moved: std::collections::BTreeMap<&str, Vec<String>> =
        std::collections::BTreeMap::new();
    let mut checked = 0usize;
    let mut unrecorded = Vec::new();
    for case in crate::cases::all() {
        let Ok(recording) = crate::recording::read(case.name()) else {
            // A case nothing has recorded yet is unrecorded for that reason alone.
            unrecorded.push(case.name());
            continue;
        };
        let inputs = case
            .inputs()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        let fed = crate::case::inputs_node(&inputs);
        for answer in &recording.answers {
            for outcome in &answer.outcomes {
                let Some(recorded) = outcome.transcript.root.child(crate::case::INPUTS_SITE) else {
                    moved
                        .entry(case.name())
                        .or_default()
                        .push("its recording states no input fingerprint".to_owned());
                    continue;
                };
                checked += 1;
                if *recorded == fed {
                    continue;
                }
                let why = moved.entry(case.name()).or_default();
                for input in &recorded.children {
                    match fed.child(&input.name) {
                        Some(ours) if ours.observed == input.observed => {}
                        Some(_) => why.push(format!("{} differs", input.name)),
                        None => why.push(format!("{} is missing", input.name)),
                    }
                }
                for input in &fed.children {
                    if recorded.child(&input.name).is_none() {
                        why.push(format!("{} is extra", input.name));
                    }
                }
            }
        }
    }
    assert!(
        checked > 0,
        "the suite holds no recorded answer to check an input fingerprint against"
    );
    assert_eq!(
        stale_set_diff(&moved, &STALE),
        None,
        "{checked} recorded answers checked (cases with no recording at all, which this says \
         nothing about: {})",
        unrecorded.join(", ")
    );
}

/// Every AIR input a case states is the digest of a **committed fixture text**, never of the
/// bitcode `llvm-as` assembles from one.
///
/// `llvm-as`'s output is a function of the text *and the assembler's release*: the same
/// `fixtures/public/fragment_constant_color.ll` assembles to `1a4cc972040870f8` under Homebrew LLVM
/// 23.1.4 and to `38d752a345c98db2` under 23.1.1. So a fingerprint holding those bytes can only
/// match on the host that assembled them, and nine cases of the archive and dynamic-library
/// families read `unrecorded: the inputs this run fed are not the recording's: air differs` on
/// every other host. The sharper cost is the one that made this a test: a case that never compared
/// holds no verdict, so a `--check` run off the recording host reported two `known-gaps-rt.tsv`
/// rows as looking fixed and would have retired live ledger rows.
///
/// [`crate::recording::ShaderRef`] already states the rule for a recording's own shader digests --
/// the text is what the tree commits and what every host reads alike. This holds the **input**
/// fingerprint to the same rule, and it is the rule rather than a list of case names: an AIR input
/// must be the digest of one of the texts the case's own [`crate::case::Case::shaders`] names.
///
/// It also means no case needs an assembler to state its fingerprint, which is why this test runs
/// where `llvm-as` does not.
#[test]
fn every_air_input_is_a_committed_fixture_texts_digest() {
    let mut checked = 0usize;
    let mut wrong = Vec::new();
    for case in crate::cases::all() {
        let shaders = case
            .shaders()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        let committed: std::collections::BTreeMap<&str, &str> = shaders
            .iter()
            .map(|shader| (shader.source_sha256.as_str(), shader.fixture.as_str()))
            .collect();
        let inputs = case
            .inputs()
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        for input in inputs {
            // The AIR inputs, however a family names them: `air`, `air-typed`, `air-0`,
            // `air:px_positions`.
            if !input.name.starts_with("air") {
                continue;
            }
            checked += 1;
            if committed.contains_key(input.digest.hex.as_str()) {
                continue;
            }
            wrong.push(format!(
                "{}: {} is {}, which is none of the texts the case names ({})",
                case.name(),
                input.name,
                input.digest.hex,
                committed.values().copied().collect::<Vec<_>>().join(", "),
            ));
        }
    }
    assert!(
        checked > 0,
        "no case states an AIR input, so this says nothing"
    );
    assert!(
        wrong.is_empty(),
        "{checked} AIR inputs checked; these are digests of something the tree does not commit, \
         so they can only match on the host that produced them:\n{}",
        wrong.join("\n")
    );
}

/// Why the cases whose input fingerprints have moved are not the ones named as stale, if they are
/// not: what [`every_cases_inputs_are_the_ones_its_recording_was_taken_from`] fails with, or
/// `None` when the two sets are the same.
///
/// `moved` holds each case that no longer states its recording's inputs, with what moved for it;
/// `named` is the set the test states. Comparing them as sets rather than asserting a floor of
/// zero is what makes both halves hold: a case that moved and is named nowhere fails, and a name
/// whose case states its recording's inputs again fails too.
///
/// It is a helper rather than an assertion inside the test so that
/// [`a_moved_fingerprint_and_a_name_that_outlived_its_case_both_fail`] can exercise both halves
/// over fabricated sets. With `STALE` empty, the second half is unreachable from the test itself
/// however it is worded, because nothing reaches that path until a name exists -- and an
/// unreachable direction is not a direction the suite holds.
fn stale_set_diff(
    moved: &std::collections::BTreeMap<&str, Vec<String>>,
    named: &[&str],
) -> Option<String> {
    let found: std::collections::BTreeSet<&str> = moved.keys().copied().collect();
    let named: std::collections::BTreeSet<&str> = named.iter().copied().collect();
    if found == named {
        return None;
    }
    let mut said = Vec::new();
    let unexpected: Vec<&str> = found.difference(&named).copied().collect();
    if !unexpected.is_empty() {
        said.push(format!(
            "these cases no longer state the inputs their recordings were taken from, so each is \
             Unrecorded at replay for a reason that is this suite's and not Metal's:\n{}",
            unexpected
                .iter()
                .map(|case| format!("{case}: {}", moved[case].join(", ")))
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    let spent: Vec<&str> = named.difference(&found).copied().collect();
    if !spent.is_empty() {
        said.push(format!(
            "these cases are named as stale but state the inputs their recordings were taken \
             from, so each name stands behind nothing and must go: {spent:?}"
        ));
    }
    Some(said.join("\n"))
}

/// Both directions of the stale set hold, over fabricated sets: a case whose fingerprint moved
/// and that nothing names fails, and a name whose case states its recording's inputs again fails.
///
/// The second direction is the one that cannot be reached through
/// [`every_cases_inputs_are_the_ones_its_recording_was_taken_from`] while `STALE` is empty, which
/// is exactly why it is checked here instead of being read off a passing run.
#[test]
fn a_moved_fingerprint_and_a_name_that_outlived_its_case_both_fail() {
    let none = std::collections::BTreeMap::new();
    assert_eq!(stale_set_diff(&none, &[]), None);
    let mut moved = std::collections::BTreeMap::new();
    moved.insert(
        "buffer-fills-of-every-size",
        vec!["private-buffer:0 differs".to_owned()],
    );
    let said = stale_set_diff(&moved, &[]).expect("a moved fingerprint nothing names");
    assert!(said.contains("buffer-fills-of-every-size"), "{said}");
    assert!(said.contains("private-buffer:0 differs"), "{said}");
    assert!(said.contains("not Metal's"), "{said}");
    // Naming it is what parks it, and it parks that case alone.
    assert_eq!(
        stale_set_diff(&moved, &["buffer-fills-of-every-size"]),
        None
    );
    let said = stale_set_diff(&moved, &["buffer-blit-any-range"])
        .expect("a moved case parked under another case's name");
    assert!(said.contains("buffer-fills-of-every-size"), "{said}");
    assert!(said.contains("buffer-blit-any-range"), "{said}");
    // And the name has to go when the case comes back, whether by a re-record or, as the three
    // buffer-blit cases did, by the fingerprint keeping the bytes it always had.
    let said = stale_set_diff(&none, &["buffer-fills-of-every-size"])
        .expect("a name that outlived its case");
    assert!(said.contains("buffer-fills-of-every-size"), "{said}");
    assert!(said.contains("stands behind nothing"), "{said}");
}

/// Reading a committed recording and writing it back changes **no byte**, for every case in the set.
///
/// The corollary the ceiling defect taught: *the check that an invariant holds must survive the
/// operation twice.* A record is written by one measurement and read by every later one, so any
/// asymmetry between the two — a field the writer omits and the reader defaults differently, a map
/// that serialises in an order its type does not fix, a number that round-trips through a narrower
/// form — drifts a little on each pass and is invisible on any single one.
///
/// This holds the whole committed set rather than one synthetic record: the combinations are the ones
/// real recordings hold.
#[test]
fn reading_a_recording_and_writing_it_back_changes_no_byte() {
    let mut checked = 0;
    let mut drifted = Vec::new();
    for case in crate::cases::all() {
        let path = crate::recording::recording_path(case.name());
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let held: crate::recording::Recording = match serde_json::from_str(&text) {
            Ok(held) => held,
            Err(why) => {
                drifted.push(format!("{}: does not parse: {why}", case.name()));
                continue;
            }
        };
        let mut again = serde_json::to_string_pretty(&held).expect("it serialises");
        again.push('\n');
        if again != text {
            drifted.push(format!(
                "{}: {} bytes in, {} bytes out",
                case.name(),
                text.len(),
                again.len()
            ));
        }
        checked += 1;
    }
    assert!(
        drifted.is_empty(),
        "{} of {checked} recording(s) changed on a read-and-write round trip:\n  {}",
        drifted.len(),
        drifted.join("\n  ")
    );
    assert!(checked > 0, "no recording was read, so this proved nothing");
}

/// A side for the creation-handler family: the real case body, with the handler's delivery stated
/// by the test rather than taken from a device.
///
/// It exists for one reason — to **falsify** the family's arrival site. An asynchronous case can
/// pass by never running its handler at all, so the one check that must be shown to fail is
/// "the handler did not arrive", and there is no way to make a real Metal handler not run.
struct HandlerStub {
    /// Whether the creation handler ran. `false` is the suppressed callback.
    arrives: bool,
}

/// The facts the stub's delivered compute state answers, whatever asked.
fn stub_compute_facts() -> crate::pipeline_facts::ComputeStateFacts {
    crate::pipeline_facts::ComputeStateFacts {
        label: Ok(None),
        device_is_the_cases: Ok(true),
        static_threadgroup_memory_length: 0,
        support_indirect_command_buffers: false,
        imageblock_memory_length: Ok(0),
        required_threads_per_threadgroup: [0, 0, 0],
    }
}

impl Side for HandlerStub {
    fn venue(&self) -> Venue {
        venue_named("the stub")
    }

    fn library(&mut self, _source: &ShaderSource<'_>) -> Answer<Handle> {
        Ok(Handle(0))
    }

    fn compute_pipeline(&mut self, _library: Handle, _entry: &str) -> Answer<Handle> {
        Err(Failure::unavailable("compute_pipeline"))
    }

    fn buffer(&mut self, _bytes: &[u8]) -> Answer<Handle> {
        Err(Failure::unavailable("buffer"))
    }

    fn zeroed_buffer(&mut self, _length: usize) -> Answer<Handle> {
        Err(Failure::unavailable("zeroed_buffer"))
    }

    fn dispatch(
        &mut self,
        _pipeline: Handle,
        _bindings: &crate::case::Bindings<'_>,
        _groups: [u32; 3],
        _threads: [u32; 3],
    ) -> Answer<Handle> {
        Err(Failure::unavailable("dispatch"))
    }

    fn compute_pipeline_with_stage_input(
        &mut self,
        _library: Handle,
        _entry: &str,
        _stage_input: &crate::case::StageInput,
    ) -> Answer<Handle> {
        Err(Failure::unavailable("compute_pipeline_with_stage_input"))
    }

    fn dispatch_threads(
        &mut self,
        _pipeline: Handle,
        _bindings: &crate::case::Bindings<'_>,
        _stage_in: &[crate::case::StageInRegion],
        _grid: [u32; 3],
        _threads: [u32; 3],
    ) -> Answer<Handle> {
        Err(Failure::unavailable("dispatch_threads"))
    }

    fn wait(&mut self, _command_buffer: Handle) -> Answer<Value> {
        Err(Failure::unavailable("wait"))
    }

    fn read_buffer(&mut self, _buffer: Handle, _offset: u64, _length: usize) -> Answer<Vec<u8>> {
        Err(Failure::unavailable("read_buffer"))
    }

    fn announced(&mut self) -> Vec<String> {
        Vec::new()
    }

    fn pipeline_both_paths(
        &mut self,
        _library: Handle,
        _form: &crate::pipeline_handlers::Form<'_>,
    ) -> Answer<crate::pipeline_handlers::BothPaths> {
        use crate::pipeline_handlers::{BothPaths, Delivered, Handled, StateFacts};
        let delivered = Delivered::made(StateFacts::Compute(stub_compute_facts()));
        let handler = match self.arrives {
            true => Handled::answered(delivered.clone()),
            false => Handled::never_arrived(),
        };
        Ok(BothPaths::new(handler, delivered))
    }
}

/// The transcript `case` leaves when it runs on `side`, as a replay builds one.
fn transcript_of(case: &dyn Case, side: &mut dyn Side) -> Transcript {
    let mut sites = Sites::new();
    let _ = case.run(side, &mut sites);
    sites.notices::<&str>(NOTICES_SITE, &[]);
    sites.finish()
}

/// **A creation handler that never ran is a divergence, not a pass.**
///
/// This is the falsification the asynchronous family needs. A case that waits on a handler with a
/// bound can "pass" by timing out every time — the state it compares is simply never read — so the
/// arrival site has to be one the comparison reads, and a timeout has to be visible as a timeout.
///
/// The test runs the **real case body** twice: once against a side whose handler arrives, which
/// stands in for the recorded Metal answer, and once against a side whose handler is suppressed.
/// The comparison must report a divergence, and it must name the arrival site: a diff that said
/// only "the facts are missing" would leave a reader unable to tell a timeout from a creation that
/// failed.
#[test]
fn a_creation_handler_that_never_ran_is_divergent_not_a_pass() {
    let case = crate::cases::named("pipeline-handler-compute-function")
        .expect("the compute-function handler case");
    let metal = transcript_of(case.as_ref(), &mut HandlerStub { arrives: true });
    // The control: the same body, the same side, the handler arriving. Without this the test
    // could pass because the case never compares anything at all.
    let arrived = transcript_of(case.as_ref(), &mut HandlerStub { arrives: true });
    let same = compare(
        &metal,
        &arrived,
        &case.allowances(),
        Offered::new(&[], &Validated::Ran),
    );
    assert!(same.is_exact(), "the arriving run is not exact: {same:?}");

    let timed_out = transcript_of(case.as_ref(), &mut HandlerStub { arrives: false });
    let found = compare(
        &metal,
        &timed_out,
        &case.allowances(),
        Offered::new(&[], &Validated::Ran),
    );
    assert!(
        !found.divergences.is_empty(),
        "a suppressed creation handler compared exact: {found:?}"
    );
    let paths: Vec<&str> = found
        .divergences
        .iter()
        .map(|divergence| divergence.path.as_str())
        .collect();
    assert!(
        paths.iter().any(|path| path.ends_with("/arrival")),
        "no divergence names the arrival site: {paths:?}"
    );
    assert!(
        paths
            .iter()
            .any(|path| path.ends_with("/the-two-paths-agree")),
        "no divergence names the two paths disagreeing: {paths:?}"
    );
}

/// Widening [`crate::case::SamplerSpec`] to all fourteen of `MTLSamplerDescriptor`'s fields did
/// not move one committed recording's input fingerprint.
///
/// This is the test that had to exist before the eight fields were added. A case's recording is
/// the answer to the inputs it was taken from, and the sampler state is one of those inputs, so a
/// `words()` that wrote a field unconditionally would have decayed **every** recording in the
/// suite at once — 111 cases make a sampler — and the suite would have needed re-recording whole.
/// The words a default state and an argument-buffer state write are pinned here as bytes, so the
/// only way to decay them is to edit this test and say so.
#[test]
fn the_default_sampler_words_are_the_words_they_always_were() {
    use crate::case::SamplerSpec;
    // Nearest, nearest, clamp to edge, clamp to edge, transparent black, normalized: the six
    // words `words()` wrote before `mipFilter` and the seven fields beside it existed.
    let six: Vec<u8> = [0u32, 0, 0, 0, 0, 1]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    assert_eq!(SamplerSpec::new().words(), six);
    let mut seven = six.clone();
    seven.extend(1u32.to_le_bytes());
    assert_eq!(SamplerSpec::new().for_argument_buffer().words(), seven);
}

/// Each of the seven fields added to [`crate::case::SamplerSpec`] fingerprints apart from every
/// other and from `supportArgumentBuffers`.
///
/// `supportArgumentBuffers` writes a bare `1`, so an added field writing its raw ordinal would
/// have made a `mipFilter` of `Nearest` fingerprint as an argument-buffer state: two different
/// sampler states, one fingerprint, and a recording of one standing as the answer for the other.
/// The tag word is what keeps them apart, and this is what holds it.
#[test]
fn the_tagged_sampler_words_tell_every_field_apart() {
    use crate::case::SamplerSpec;
    use metal2vulkan::metal::{CompareFunction, SamplerAddressMode, SamplerMipFilter};
    use std::collections::BTreeSet;

    let mut specs = vec![SamplerSpec::new(), SamplerSpec::new().for_argument_buffer()];
    let mut one = SamplerSpec::new();
    one.mip_filter = SamplerMipFilter::Nearest;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.r_address_mode = SamplerAddressMode::Repeat;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.lod_min_clamp = 1.0;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.lod_max_clamp = 1.0;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.lod_average = true;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.max_anisotropy = 2;
    specs.push(one);
    let mut one = SamplerSpec::new();
    one.compare_function = CompareFunction::Less;
    specs.push(one);

    let words: BTreeSet<Vec<u8>> = specs.iter().map(SamplerSpec::words).collect();
    assert_eq!(
        words.len(),
        specs.len(),
        "two of the nine states fingerprint alike"
    );
    // A clamp fingerprints as its bits, so a signed zero and a NaN are each their own input
    // rather than values a float comparison would fold into the default or into each other.
    let mut zero = SamplerSpec::new();
    zero.lod_min_clamp = -0.0;
    let mut nan = SamplerSpec::new();
    nan.lod_min_clamp = f32::NAN;
    assert_ne!(zero.words(), SamplerSpec::new().words());
    assert_ne!(nan.words(), SamplerSpec::new().words());
    assert_ne!(zero.words(), nan.words());
}

// ---------------------------------------------------------------------------------------------
// A case's verdict is a function of that case alone.
// ---------------------------------------------------------------------------------------------

/// A translator refusal is the venue's lack only where the device offers none of its alternatives:
/// an alternative whose features and extensions it all offers makes the refusal the runtime's
/// (`rt_side::offers_one`); a limit, a missing feature, or a refusal naming no alternative does not.
#[test]
fn a_refusal_of_what_the_device_offers_is_the_runtime_s() {
    use metal2vulkan::device::{ApiVersion, DeviceDescription, VkExtension, VkFeature};
    use metal2vulkan::error::{Capability, Feature, Unsupported};
    let mut offered = DeviceDescription::new(ApiVersion::V1_3);
    offered.features.insert(VkFeature::SampleRateShading);
    let feature = |f| Capability::Feature(f);
    let any = |alternatives| Unsupported::needs_any_of(Feature::SampleRateShading, alternatives);
    let offers = |u: &Unsupported| crate::rt_side::offers_one(&offered, u);
    assert!(offers(&any(vec![vec![feature(
        VkFeature::SampleRateShading
    )]])));
    // One alternative offered whole is enough; one offered in part is not.
    assert!(offers(&any(vec![
        vec![Capability::Extension(VkExtension::ExtShaderStencilExport)],
        vec![feature(VkFeature::SampleRateShading)],
    ])));
    assert!(!offers(&any(vec![vec![
        feature(VkFeature::SampleRateShading),
        feature(VkFeature::ShaderDrawParameters),
    ]])));
    assert!(!offers(&any(vec![vec![Capability::Extension(
        VkExtension::ExtShaderStencilExport
    )]])));
    assert!(!offers(&Unsupported::not_implemented(
        Feature::SampleRateShading
    )));
}

/// Every object of the consumer's own ([`crate::known_gaps::ConsumerObject`]) is named in
/// metal2vulkan-runtime's README, in its section of what the consumer implements: a row may say the
/// consumer implements an object only where the runtime's contract says so.
#[test]
fn every_object_of_the_consumer_s_own_is_named_in_rt_s_readme() {
    use crate::known_gaps::ConsumerObject;
    let path = metal2vulkan_devtools::workspace_dir().join("crates/metal2vulkan-runtime/README.md");
    let readme = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    let section: String = (readme.lines())
        .skip_while(|line| *line != "## What the consumer implements")
        .skip(1)
        .take_while(|line| !line.starts_with("## "))
        .collect::<Vec<&str>>()
        .join(" ");
    assert!(
        !section.is_empty(),
        "rt's README has no section of what the consumer implements"
    );
    for object in ConsumerObject::ALL {
        for named in object.name().split(", ") {
            assert!(
                section.contains(&format!("`{named}`")),
                "rt's README does not name {named} as the consumer's ({object:?})"
            );
        }
    }
}

/// A view's facts record the parent's five sites and the view's own five apart: a side whose
/// consumer keeps the parent records its failure at the parent's sites alone, and its answers at
/// the shape and swizzle sites, which stay compared against Metal.
#[test]
fn a_view_s_own_facts_are_recorded_apart_from_its_parent_s() {
    use crate::case::Failure;
    use crate::texture_views::{ViewFacts, ViewParent};
    use crate::transcript::{Observed, Value};
    let failure = Failure::named("TheConsumers", "the consumer keeps the parent");
    let mut facts = ViewFacts {
        parent: Err(failure.clone()),
        swizzle: [2, 3, 4, 5],
        texture_type: 3,
        pixel_format: 70,
        mipmap_level_count: 2,
        array_length: 4,
    };
    let at = |facts: &ViewFacts, site: &str| {
        let node = facts.node("view");
        (node.child(site))
            .unwrap_or_else(|| panic!("no site {site}"))
            .observed
            .clone()
    };
    let parent_sites = [
        "has_parent",
        "expected_parent",
        "parent_relative_level",
        "parent_relative_slice",
        "shareable",
    ];
    for site in parent_sites {
        assert_eq!(
            at(&facts, site),
            Observed::value(failure.recorded()),
            "{site}"
        );
    }
    for (site, value) in [
        ("texture_type", 3),
        ("pixel_format", 70),
        ("mipmap_level_count", 2),
        ("array_length", 4),
    ] {
        assert_eq!(
            at(&facts, site),
            Observed::value(Value::Uint(value)),
            "{site}"
        );
    }
    let swizzle = at(&facts, "swizzle");
    assert_ne!(swizzle, Observed::value(failure.recorded()), "the swizzle");
    facts.parent = Ok(ViewParent {
        has_parent: true,
        expected_parent: true,
        parent_relative_level: 1,
        parent_relative_slice: 2,
        shareable: false,
    });
    assert_eq!(at(&facts, "has_parent"), Observed::value(Value::Bool(true)));
    assert_eq!(
        at(&facts, "parent_relative_slice"),
        Observed::value(Value::Uint(2))
    );
    assert_eq!(
        at(&facts, "swizzle"),
        swizzle,
        "the swizzle, whatever the parent"
    );
}

/// The ledger's three typed reasons parse from a row's waiting-on head with the lane, census run
/// or object they name, a head without its name or with an object off the closed list is refused,
/// and the count lines sum each by name.
#[test]
fn the_ledger_s_typed_reasons_parse_and_count() {
    use crate::known_gaps::{open_work, parse, ConsumerObject, Reason};
    let row = |waiting_on: &str| format!("a-case\t*\trefused\tcase/site\tErr(X)\t{waiting_on}\n");
    let text = [
        row("refused: not built yet (render). The pipeline's multisample state."),
        row("refused: not built yet (render)"),
        row("refused: not built yet (identity)"),
        row("refused: no stream uses it yet (census-1)"),
        row("refused: the consumer's own (MTLHeap). The runtime keeps no heap object."),
        row("The device's own answer (rule 1)."),
    ]
    .concat();
    let ledger = parse(&text).expect("the rows parse");
    let reasons: Vec<Reason> = ledger.iter().map(|known| known.reason()).collect();
    assert_eq!(
        reasons,
        [
            Reason::NotBuiltYet {
                lane: "render".to_owned()
            },
            Reason::NotBuiltYet {
                lane: "render".to_owned()
            },
            Reason::NotBuiltYet {
                lane: "identity".to_owned()
            },
            Reason::NoStreamUsesIt {
                census: "census-1".to_owned()
            },
            Reason::TheConsumers {
                object: ConsumerObject::Heap
            },
            Reason::Words,
        ]
    );
    assert_eq!(
        open_work(&ledger, "known-gaps-rt.tsv"),
        "known-gaps-rt.tsv: 3 row(s) not built yet (identity 1, render 2), the cutover's \
         remaining work; 1 row(s) no stream uses yet (census-1 1)\nknown-gaps-rt.tsv: 1 row(s) \
         the consumer's own (MTLHeap 1), which its consumer implements and the cutover does not count"
    );
    for object in ConsumerObject::ALL {
        let named = format!("refused: the consumer's own ({}). Words.", object.name());
        let ledger = parse(&row(&named)).expect("a listed object parses");
        assert_eq!(ledger[0].reason(), Reason::TheConsumers { object });
    }
    let unlisted = parse(&row("refused: the consumer's own (MTLDevice)")).expect_err("unlisted");
    assert!(unlisted.contains("closed list"), "{unlisted}");
    for malformed in [
        "refused: not built yet",
        "refused: no stream uses it yet ()",
        "refused: the consumer's own",
    ] {
        let refused = parse(&row(malformed)).expect_err(malformed);
        assert!(refused.contains("names who"), "{refused}");
    }
}

/// A site only ours holds whose value is our typed error is our refusal of a call Metal answered:
/// a case records a piece of work's failure where it failed, and Metal's piece did not fail, so
/// Metal holds no site for it. It reads as a refusal at that site, and a site only ours holds
/// whose value is an answer still diverges.
#[test]
fn a_failure_only_ours_records_is_a_refusal() {
    let row = |extra: Option<Node>| {
        let mut row = Node::branch("row", Vec::new())
            .with(Node::leaf("coverage", Observed::value(Value::set(["4,3"]))));
        if let Some(extra) = extra {
            row = row.with(extra);
        }
        Transcript::new(vec![row])
    };
    let metal = row(None);
    let refused = Failure::named("Error::Unsupported", "a draw with Points is not built");
    let ours = row(Some(Node::leaf(
        "pass",
        Observed::value(refused.recorded()),
    )));
    let found = compare(&metal, &ours, &[], Offered::notices(&[]));
    assert!(found.divergences.is_empty(), "{:?}", found.divergences);
    assert_eq!(found.refusals.len(), 1, "{:?}", found.refusals);
    assert_eq!(found.refusals[0].path, "case/row/pass");
    let answered = row(Some(Node::leaf("pass", Observed::value(Value::Bool(true)))));
    let found = compare(&metal, &answered, &[], Offered::notices(&[]));
    assert!(found.refusals.is_empty(), "{:?}", found.refusals);
    assert_eq!(found.divergences.len(), 1, "{:?}", found.divergences);
}
