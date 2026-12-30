//! The words themselves: what the layer says of one encoder, as far as this model follows it.

use super::{Encoder, Event, Heard, Means, Pipeline, Slot, Stage, Table, Target, FETCHED};
use metal2vulkan::metal::PixelFormat;
use std::collections::{BTreeMap, BTreeSet};

/// One kind of word the model follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// A state set to the value it has.
    RedundantState,
    /// A state set anew that nothing ran under.
    PreviousUnused,
    /// An object set at the slot that holds it.
    SetAgain,
    /// A slot set that nothing behind it used.
    SetAndUnused,
    /// An encoder in which nothing ran.
    WithoutWork,
    /// A stored attachment the draw writes, bound to a slot the fragment function uses.
    AttachmentRead,
    /// A texture whose usage leaves out what the pass or the function does with it.
    Usage,
    /// A texture of a format no shader writes, bound where the function writes.
    FormatWritten,
    /// A function table a function calls through, and none set.
    TableMissing,
    /// One offset of the visibility buffer, twice in an encoder.
    VisibilityOffset,
    /// A buffer the vertex descriptor lays out or an attribute of it lies in, and none set where a
    /// draw runs.
    VertexBufferMissing,
    /// A vertex descriptor's buffer stepped per vertex, for a post-tessellation function.
    PatchByVertex,
    /// A blend that takes the fragment function's second output, beside another attachment.
    SecondOutputBeside,
}

impl Kind {
    /// Every kind, in the order a line names them.
    pub const ALL: [Self; 13] = [
        Self::RedundantState,
        Self::PreviousUnused,
        Self::SetAgain,
        Self::SetAndUnused,
        Self::WithoutWork,
        Self::AttachmentRead,
        Self::Usage,
        Self::FormatWritten,
        Self::TableMissing,
        Self::VisibilityOffset,
        Self::VertexBufferMissing,
        Self::PatchByVertex,
        Self::SecondOutputBeside,
    ];

    /// What a line calls it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::RedundantState => "a state set to the value it has",
            Self::PreviousUnused => "a state set and set anew with nothing run",
            Self::SetAgain => "an object set again at its slot",
            Self::SetAndUnused => "a slot set and not used",
            Self::WithoutWork => "an encoder without work",
            Self::AttachmentRead => "a stored attachment bound and written",
            Self::Usage => "a texture without the usage it needs",
            Self::FormatWritten => "a format no shader writes",
            Self::TableMissing => "a function table not set",
            Self::VisibilityOffset => "a visibility offset used twice",
            Self::VertexBufferMissing => "a vertex descriptor's buffer not set",
            Self::PatchByVertex => "a patch's buffer stepped per vertex",
            Self::SecondOutputBeside => "a second output blended beside another attachment",
        }
    }
}

/// One word: its kind, and where the encoder earns it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Word {
    pub kind: Kind,
    pub at: String,
}

/// `MTLTextureUsageShaderRead`, `ShaderWrite` and `RenderTarget`.
const READ: u64 = 1;
const WRITE: u64 = 2;
const TARGET: u64 = 4;

/// The usage of a texture whose blocks a shader writes, which is a write too.
const BLOCK_WRITE: u64 = 0x10000;

/// The call the layer names for `call`: a plural form is said as its singular one, and the two
/// faces' references as the one call that sets both.
fn said(call: &'static str) -> &'static str {
    match call {
        "setViewports" => "setViewport",
        "setScissorRects" => "setScissorRect",
        "setBlendColor" => "setBlendColorRed",
        "setStencilFrontReferenceValue" => "setStencilReferenceValue",
        call => call,
    }
}

/// Whether a shader writes `format`, as far as the recordings say otherwise.
fn written_by_shaders(format: PixelFormat) -> bool {
    !matches!(
        format,
        PixelFormat::RGB10A2UnormSRGB
            | PixelFormat::RGB84202P
            | PixelFormat::YCBCR84202P
            | PixelFormat::RGB104202P
            | PixelFormat::YCBCR104202P
    )
}

/// What a slot holds.
struct Held<'a> {
    object: Option<u32>,
    beside: &'a str,
    used: bool,
}

/// One encoder, as its events come.
struct Open<'a> {
    heard: &'a Heard,
    encoder: &'a Encoder,
    words: Vec<Word>,
    /// Each state's value, and whether something ran under it.
    states: BTreeMap<&'static str, (&'a str, bool)>,
    slots: BTreeMap<Slot, Held<'a>>,
    pipeline: Option<&'a Pipeline>,
    writes_depth: bool,
    /// The offset the draws' visibility goes to, and those it went to before.
    visibility: Option<u64>,
    offsets: BTreeSet<u64>,
    ran: bool,
}

/// What the layer says of `encoder`, in the order it says it.
pub(super) fn of(heard: &Heard, encoder: &Encoder) -> Vec<Word> {
    let mut open = Open {
        heard,
        encoder,
        words: Vec::new(),
        states: BTreeMap::new(),
        slots: BTreeMap::new(),
        pipeline: None,
        writes_depth: false,
        visibility: None,
        offsets: BTreeSet::new(),
        ran: false,
    };
    open.begins();
    for event in &encoder.events {
        open.takes(event);
    }
    open.ends();
    open.words
}

impl<'a> Open<'a> {
    fn say(&mut self, kind: Kind, at: impl Into<String>) {
        let at = at.into();
        self.words.push(Word { kind, at });
    }

    /// Whether `texture` lacks `usage`. One made with no usage at all may be put to any, but no shader
    /// writes a swizzled one.
    fn lacks(&self, texture: u32, usage: u64) -> bool {
        let known = self.encoder.textures.get(&texture);
        known.is_some_and(|of| {
            let mut has = match of.usage {
                0 => READ | WRITE | TARGET,
                usage => usage,
            };
            if of.swizzled {
                has &= !WRITE;
            }
            if has & BLOCK_WRITE != 0 {
                has |= WRITE;
            }
            has & usage == 0
        })
    }

    fn begins(&mut self) {
        for (index, target) in self.encoder.targets.iter().enumerate() {
            if target.is_some_and(|at| self.lacks(at.texture, TARGET)) {
                self.say(Kind::Usage, format!("colour attachment {index}"));
            }
        }
    }

    fn takes(&mut self, event: &'a Event) {
        match event {
            Event::State { call, value, means } => self.state(call, value, *means),
            Event::Bind {
                slot,
                object,
                beside,
            } => self.bind(*slot, *object, beside),
            Event::Offset { slot, beside } => {
                if let Some(held) = self.slots.get(slot) {
                    self.bind(*slot, held.object, beside);
                }
            }
            // The layer does not follow what a range of commands uses.
            Event::Runs(call) if call.starts_with("execute") => self.ran = true,
            Event::Runs(_) => self.runs(),
            Event::Other(_) => {}
        }
    }

    fn state(&mut self, call: &'static str, mut value: &'a str, means: Means) {
        match means {
            Means::Pipeline(handle) => {
                let render = self.encoder.render;
                let mut all = self.heard.pipelines.iter();
                self.pipeline = all.find(|it| it.render == render && it.handle == handle);
            }
            // Two states of one descriptor are one object.
            Means::DepthState(handle) => {
                if let Some((descriptor, writes)) = self.heard.depth_states.get(handle as usize) {
                    (value, self.writes_depth) = (descriptor, *writes);
                }
            }
            Means::Visibility(offset) => {
                if let Some(at) = offset.filter(|_| offset != self.visibility) {
                    if !self.offsets.insert(at) {
                        self.say(Kind::VisibilityOffset, at.to_string());
                    }
                }
                self.visibility = offset;
            }
            Means::Factors => return,
            Means::Value => {}
        }
        let call = said(call);
        let held = self.states.get(call).copied();
        let same = held.is_some_and(|(held, _)| held == value);
        if same {
            self.say(Kind::RedundantState, call);
        }
        let used = held.is_none_or(|(_, used)| used);
        if !used {
            self.say(Kind::PreviousUnused, call);
        }
        self.states.insert(call, (value, same && used));
    }

    fn bind(&mut self, slot: Slot, object: Option<u32>, beside: &'a str) {
        let mut used = false;
        if let Some(held) = self.slots.get(&slot) {
            // Bytes are copied anew each time.
            let kept = object.is_some() || slot.1 == Table::ThreadgroupMemory;
            let same = kept && held.object == object && held.beside == beside;
            used = same && held.used;
            if !held.used {
                self.say(Kind::SetAndUnused, slot.to_string());
            }
            if same {
                self.say(Kind::SetAgain, slot.to_string());
            }
        }
        let held = Held {
            object,
            beside,
            used,
        };
        self.slots.insert(slot, held);
    }

    fn runs(&mut self) {
        self.ran = true;
        for (_, used) in self.states.values_mut() {
            *used = true;
        }
        let Some(pipeline) = self.pipeline else {
            // A pipeline this model holds nothing of may use every slot.
            self.slots.values_mut().for_each(|held| held.used = true);
            return;
        };
        for (slot, held) in &mut self.slots {
            // An array of samplers shows in a function's bindings as its first alone.
            let below = |used: &Slot| used.0 == slot.0 && used.1 == slot.1 && used.2 < slot.2;
            held.used |= slot.1 == Table::Sampler && pipeline.used.iter().any(|(at, _)| below(at));
        }
        for (slot, access) in &pipeline.used {
            let Some(held) = self.slots.get_mut(slot) else {
                if slot.1 == Table::FunctionTable {
                    self.say(Kind::TableMissing, slot.to_string());
                }
                if access == FETCHED {
                    self.say(Kind::VertexBufferMissing, slot.to_string());
                }
                continue;
            };
            held.used = true;
            if let (Table::Texture, Some(texture)) = (slot.1, held.object) {
                self.reaches(pipeline, *slot, texture, access);
            }
        }
    }

    /// Whether the view `texture` holds a level and a slice `target` renders into.
    fn meets(&self, target: &Target, texture: u32) -> bool {
        let (whole, level, slice) = self.heard.whole(target.texture);
        let (level, slice) = (level + target.level, slice + target.slice);
        let (read, first_level, first_slice) = self.heard.whole(texture);
        let known = self.encoder.textures.get(&texture);
        known.is_some_and(|of| {
            whole == read
                && (first_level..first_level + of.levels).contains(&level)
                && slice < first_slice + of.slices
                && first_slice < slice + target.slices
        })
    }

    /// The words of `texture` at `slot`, which `pipeline`'s function takes for `access`.
    fn reaches(&mut self, pipeline: &Pipeline, slot: Slot, texture: u32, access: &str) {
        let writes = access.contains("Write");
        if self.lacks(texture, if writes { WRITE } else { READ }) {
            self.say(Kind::Usage, slot.to_string());
        } else if writes {
            let known = self.encoder.textures.get(&texture);
            if known.is_some_and(|has| !written_by_shaders(has.format)) {
                self.say(Kind::FormatWritten, slot.to_string());
            }
        }
        if slot.0 != Stage::Fragment {
            return;
        }
        let same = |at: &Option<Target>| at.is_some_and(|at| at.stored && self.meets(&at, texture));
        let mut words: Vec<String> = (self.encoder.targets.iter().enumerate())
            .filter(|(at, target)| pipeline.writes.get(*at) == Some(&true) && same(target))
            .map(|(at, _)| format!("{slot}, colour attachment {at}"))
            .collect();
        if self.writes_depth && same(&self.encoder.depth) {
            words.push(format!("{slot}, the depth attachment"));
        }
        for at in words {
            self.say(Kind::AttachmentRead, at);
        }
    }

    fn ends(&mut self) {
        let unused = (self.slots.iter()).filter(|(_, held)| !held.used);
        for slot in unused.map(|(slot, _)| slot.to_string()).collect::<Vec<_>>() {
            self.say(Kind::SetAndUnused, slot);
        }
        if !self.ran && !self.encoder.clears {
            self.say(Kind::WithoutWork, "");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Heard, Pipeline, Slot, Stage, Table, Texels};
    use super::{Kind, FETCHED, READ, WRITE};
    use crate::case::Handle;
    use crate::compute_pass::ComputeStep;
    use crate::render::{PassColor, PassDepth, RenderPass, RenderStep, RenderWork};
    use crate::values::{StoreAction, VisibilityResultMode};
    use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType, VertexStepFunction};
    use metal2vulkan::pipeline::ColorAttachmentDescriptor;

    const TEXTURE: Slot = Slot(Stage::Fragment, Table::Texture, 0);

    /// A case whose one kernel reads buffer 0, writes texture 0 and, where `tabled`, calls through the
    /// function table 1, and whose one render pipeline reads the fragment texture 0 over one colour
    /// attachment it writes. Its depth states are one that writes, one that does not and another like
    /// the first.
    fn heard(tabled: bool) -> Heard {
        let kernel = |table| Slot(Stage::Kernel, table, 0);
        let table = Slot(Stage::Kernel, Table::FunctionTable, 1);
        Heard {
            pipelines: vec![
                Pipeline {
                    render: false,
                    handle: 0,
                    used: [
                        (kernel(Table::Buffer), "ReadOnly".to_owned()),
                        (kernel(Table::Texture), "WriteOnly".to_owned()),
                    ]
                    .into_iter()
                    .chain(tabled.then(|| (table, "ReadOnly".to_owned())))
                    .collect(),
                    writes: Vec::new(),
                },
                Pipeline {
                    render: true,
                    handle: 0,
                    used: vec![(TEXTURE, "ReadOnly".to_owned())],
                    writes: vec![true],
                },
            ],
            depth_states: [("writes", true), ("reads", false), ("writes", true)]
                .map(|(of, writes)| (of.to_owned(), writes))
                .to_vec(),
            ..Heard::default()
        }
    }

    /// The kinds of the words said of `heard`, whose textures are each of `usage` and `format`, two
    /// levels and one slice.
    fn kinds(heard: Heard, usage: u64, format: PixelFormat) -> Vec<Kind> {
        kinds_of(heard, texels(usage, format))
    }

    fn texels(usage: u64, format: PixelFormat) -> Texels {
        Texels {
            usage,
            format,
            levels: 2,
            slices: 1,
            swizzled: false,
        }
    }

    fn kinds_of(mut heard: Heard, texels: Texels) -> Vec<Kind> {
        heard.textures(0, |_| Some(texels));
        let (_, words) = heard.words().unwrap_or_default();
        words.iter().map(|word| word.kind).collect()
    }

    fn compute(steps: &[ComputeStep]) -> Vec<Kind> {
        compute_over(steps, 7, PixelFormat::RGBA8Unorm)
    }

    fn compute_over(steps: &[ComputeStep], usage: u64, format: PixelFormat) -> Vec<Kind> {
        let mut heard = heard(false);
        heard.compute("compute_pass", steps);
        kinds(heard, usage, format)
    }

    fn pass(pass: RenderPass) -> Vec<Kind> {
        let mut heard = heard(false);
        heard.work("render", &[RenderWork::Pass(pass)]);
        kinds(heard, 7, PixelFormat::RGBA8Unorm)
    }

    fn drawing(mut steps: Vec<RenderStep>) -> RenderPass {
        steps.insert(0, RenderStep::Pipeline(Handle(0)));
        steps.push(DRAW);
        let mut pass = RenderPass::clearing(vec![PassColor::cleared(Handle(0), [0.0; 4])]);
        pass.steps = steps;
        pass
    }

    const DRAW: RenderStep = RenderStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 3,
        instances: 1,
    };
    const RUN: ComputeStep = ComputeStep::DispatchThreadgroups {
        groups: [1; 3],
        threads: [1; 3],
    };
    const PIPELINE: ComputeStep = ComputeStep::Pipeline(Handle(0));
    const TABLE: ComputeStep = ComputeStep::FunctionTable {
        table: Handle(0),
        index: 1,
    };
    /// The kernel run over buffer 3 and texture 4, which it writes.
    const WRITES: [ComputeStep; 4] = [
        PIPELINE,
        ComputeStep::Buffer {
            buffer: Handle(3),
            offset: 0,
            index: 0,
        },
        ComputeStep::Texture {
            texture: Handle(4),
            index: 0,
        },
        RUN,
    ];

    fn buffer(buffer: u32, index: u32) -> ComputeStep {
        ComputeStep::Buffer {
            buffer: Handle(buffer),
            offset: 0,
            index,
        }
    }

    fn texture(texture: u32) -> RenderStep {
        RenderStep::FragmentTexture {
            texture: Handle(texture),
            index: 0,
        }
    }

    /// A case that earns a word of `kind` alone, and the nearest one that earns none: what is said of
    /// each. A kind without both does not compile.
    fn named_and_not(kind: Kind) -> [Vec<Kind>; 2] {
        let other = || ComputeStep::Pipeline(Handle(1));
        let shaded = |steps: Vec<RenderStep>| {
            let steps = [vec![texture(1)], steps].concat();
            pass(drawing(steps))
        };
        match kind {
            Kind::RedundantState => {
                [PIPELINE, other()].map(|again| compute(&[PIPELINE, RUN, again, RUN]))
            }
            Kind::PreviousUnused => [
                compute(&[other(), PIPELINE, RUN]),
                compute(&[other(), RUN, PIPELINE, RUN]),
            ],
            Kind::SetAgain => {
                [3, 4].map(|again| compute(&[PIPELINE, buffer(3, 0), RUN, buffer(again, 0), RUN]))
            }
            Kind::SetAndUnused => [1, 0].map(|index| compute(&[PIPELINE, buffer(3, index), RUN])),
            Kind::WithoutWork => [compute(&[PIPELINE]), compute(&[PIPELINE, RUN])],
            Kind::AttachmentRead => [0, 1].map(|read| pass(drawing(vec![texture(read)]))),
            Kind::Usage => {
                [READ, WRITE].map(|usage| compute_over(&WRITES, usage, PixelFormat::RGBA8Unorm))
            }
            Kind::FormatWritten => [PixelFormat::RGB84202P, PixelFormat::RGBA8Unorm]
                .map(|format| compute_over(&WRITES, WRITE, format)),
            Kind::TableMissing => [vec![], vec![TABLE]].map(|table| {
                let mut heard = heard(true);
                heard.compute("compute_pass", &[vec![PIPELINE], table, vec![RUN]].concat());
                kinds(heard, 7, PixelFormat::RGBA8Unorm)
            }),
            Kind::VisibilityOffset => [0, 16].map(|last| {
                let counting = |offset| RenderStep::VisibilityResultMode {
                    mode: VisibilityResultMode::Counting,
                    offset,
                };
                shaded(vec![counting(0), DRAW, counting(8), DRAW, counting(last)])
            }),
            Kind::VertexBufferMissing => [0, 1].map(|bound| {
                let mut heard = heard(false);
                let at = |index| Slot(Stage::Vertex, Table::Buffer, index);
                heard.pipelines[1].used = vec![(at(bound), FETCHED.to_owned())];
                let buffer = RenderStep::vertex_buffer(Handle(3), 1);
                let [mut steps, bare] = [vec![buffer], Vec::new()];
                if bound == 0 {
                    steps = bare;
                }
                heard.work("render", &[RenderWork::Pass(drawing(steps))]);
                kinds(heard, 7, PixelFormat::RGBA8Unorm)
            }),
            Kind::PatchByVertex => [VertexStepFunction::PerVertex, VertexStepFunction::PerPatch]
                .map(|step| {
                    let mut heard = heard(false);
                    heard.patch("render_pipeline", [(0, step)]);
                    kinds(heard, 7, PixelFormat::RGBA8Unorm)
                }),
            Kind::SecondOutputBeside => [2, 1].map(|attachments| {
                let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                color.blending_enabled = true;
                color.destination_rgb_blend_factor = BlendFactor::OneMinusSource1Color;
                let mut heard = heard(false);
                heard.blends("render_pipeline", &vec![Some(color); attachments]);
                kinds(heard, 7, PixelFormat::RGBA8Unorm)
            }),
        }
    }

    #[test]
    fn each_kind_is_named_and_its_nearest_neighbour_is_not() {
        for kind in Kind::ALL {
            assert_eq!(named_and_not(kind), [vec![kind], vec![]], "{kind:?}");
        }
        // The nearest of a format no shader writes is also one a shader reads.
        let mut read = heard(false);
        read.work("render", &[RenderWork::Pass(drawing(vec![texture(1)]))]);
        assert_eq!(kinds(read, 7, PixelFormat::RGB84202P), []);
    }

    #[test]
    fn a_state_set_twice_is_redundant_and_one_set_anew_unused() {
        assert_eq!(
            compute(&[PIPELINE, RUN, PIPELINE, RUN]),
            [Kind::RedundantState]
        );
        let other = ComputeStep::Pipeline(Handle(1));
        assert_eq!(compute(&[other, PIPELINE, RUN]), [Kind::PreviousUnused]);
        assert_eq!(compute(&[PIPELINE, RUN]), []);
        // A redundant state nothing ran under is both.
        let twice = [PIPELINE, PIPELINE, RUN];
        assert_eq!(
            compute(&twice),
            [Kind::RedundantState, Kind::PreviousUnused]
        );
    }

    #[test]
    fn depth_states_of_one_descriptor_are_one_state() {
        let state = |at| RenderStep::DepthStencilState(Handle(at));
        let steps = |second| vec![texture(1), state(0), DRAW, state(second)];
        assert_eq!(pass(drawing(steps(2))), [Kind::RedundantState]);
        assert_eq!(pass(drawing(steps(1))), []);
    }

    #[test]
    fn a_slot_is_set_once_for_its_object_and_only_where_it_is_used() {
        let again = [PIPELINE, buffer(3, 0), RUN, buffer(3, 0), RUN];
        assert_eq!(compute(&again), [Kind::SetAgain]);
        let moved = [PIPELINE, buffer(3, 0), RUN, buffer(4, 0), RUN];
        assert_eq!(compute(&moved), []);
        assert_eq!(
            compute(&[PIPELINE, buffer(3, 1), RUN]),
            [Kind::SetAndUnused]
        );
        let replaced = [PIPELINE, buffer(3, 0), buffer(4, 0), RUN];
        assert_eq!(compute(&replaced), [Kind::SetAndUnused]);
        let offset = |offset| ComputeStep::BufferOffset { offset, index: 0 };
        let same = [PIPELINE, buffer(3, 0), RUN, offset(0), RUN];
        assert_eq!(compute(&same), [Kind::SetAgain]);
        let other = [PIPELINE, buffer(3, 0), RUN, offset(16)];
        assert_eq!(compute(&other), [Kind::SetAndUnused]);
    }

    #[test]
    fn a_sampler_above_one_the_function_uses_may_be_of_its_array() {
        let sampler = |index| ComputeStep::Sampler {
            sampler: Handle(0),
            index,
        };
        let said = |used| {
            let mut heard = heard(false);
            let used = Slot(Stage::Kernel, Table::Sampler, used);
            (heard.pipelines[0].used).push((used, "ReadOnly".to_owned()));
            heard.compute("compute_pass", &[PIPELINE, sampler(1), RUN]);
            kinds(heard, 7, PixelFormat::RGBA8Unorm)
        };
        assert_eq!(said(0), []);
        assert_eq!(said(2), [Kind::SetAndUnused]);
    }

    #[test]
    fn an_encoder_without_work_is_said() {
        assert_eq!(compute(&[]), [Kind::WithoutWork]);
        let empty = |color| pass(RenderPass::clearing(vec![color]));
        assert_eq!(empty(PassColor::cleared(Handle(0), [0.0; 4])), []);
        assert_eq!(empty(PassColor::loaded(Handle(0))), [Kind::WithoutWork]);
        let mut dropped = PassColor::cleared(Handle(0), [0.0; 4]);
        dropped.store = StoreAction::DontCare;
        assert_eq!(empty(dropped), [Kind::WithoutWork]);
    }

    #[test]
    fn a_stored_attachment_read_as_a_texture_is_said() {
        assert_eq!(pass(drawing(vec![texture(0)])), [Kind::AttachmentRead]);
        assert_eq!(pass(drawing(vec![texture(1)])), []);
        let mut dropped = drawing(vec![texture(0)]);
        dropped.colors[0].store = StoreAction::DontCare;
        assert_eq!(pass(dropped), []);

        let depth = |state| {
            let state = RenderStep::DepthStencilState(Handle(state));
            let mut pass = drawing(vec![state, texture(1)]);
            pass.depth = Some(PassDepth::cleared(Handle(1), 1.0));
            pass
        };
        assert_eq!(pass(depth(0)), [Kind::AttachmentRead]);
        assert_eq!(pass(depth(1)), []);

        // A view of the attachment's own level holds it, and one of the level below does not.
        let view = |level| {
            let mut view = heard(false);
            view.views(Handle(2), Handle(0), level, 0);
            view.work("render", &[RenderWork::Pass(drawing(vec![texture(2)]))]);
            kinds(view, 7, PixelFormat::RGBA8Unorm)
        };
        assert_eq!(view(0), [Kind::AttachmentRead]);
        assert_eq!(view(1), []);
    }

    #[test]
    fn a_texture_needs_the_usage_and_the_format() {
        let said_of = |texels| {
            let mut heard = heard(false);
            heard.compute("compute_pass", &WRITES);
            kinds_of(heard, texels)
        };
        let said = |usage, format| compute_over(&WRITES, usage, format);
        assert_eq!(said(2, PixelFormat::RGBA8Unorm), []);
        assert_eq!(said(1, PixelFormat::RGBA8Unorm), [Kind::Usage]);
        // A texture made with no usage says nothing of what may be done with it.
        assert_eq!(said(0, PixelFormat::RGBA8Unorm), []);
        assert_eq!(said(3, PixelFormat::RGB84202P), [Kind::FormatWritten]);
        // No shader writes a swizzled one, whatever it was made for, but as whole blocks.
        for (usage, words) in [
            (0, vec![Kind::Usage]),
            (3, vec![Kind::Usage]),
            (0x10000, vec![]),
        ] {
            let swizzled = Texels {
                swizzled: true,
                ..texels(usage, PixelFormat::RGBA8Unorm)
            };
            assert_eq!(said_of(swizzled), words);
        }
    }

    #[test]
    fn an_offset_of_the_visibility_buffer_is_used_once() {
        let counting = |offset| RenderStep::VisibilityResultMode {
            mode: VisibilityResultMode::Counting,
            offset,
        };
        let back = |steps| pass(drawing(steps));
        let steps = vec![
            texture(1),
            counting(0),
            DRAW,
            counting(8),
            DRAW,
            counting(0),
        ];
        assert_eq!(back(steps), [Kind::VisibilityOffset]);
        let steps = vec![texture(1), counting(0), DRAW, counting(8)];
        assert_eq!(back(steps), []);
    }

    #[test]
    fn a_word_of_a_pipeline_comes_where_the_case_makes_it() {
        let idle = |heard: &mut Heard| heard.compute("compute_pass", &[PIPELINE]);
        let patch = |heard: &mut Heard| {
            heard.patch("render_pipeline", [(2, VertexStepFunction::PerVertex)]);
        };
        let mut before = heard(false);
        patch(&mut before);
        idle(&mut before);
        assert_eq!(before.words().unwrap().0, "render_pipeline");
        let mut behind = heard(false);
        idle(&mut behind);
        patch(&mut behind);
        assert_eq!(behind.words().unwrap().0, "compute_pass");
    }

    #[test]
    fn only_the_first_call_with_a_word_is_said() {
        let mut heard = heard(false);
        heard.compute("compute_pass", &[PIPELINE, RUN]);
        heard.compute("compute_pass", &[]);
        heard.compute("compute_pass", &[PIPELINE, RUN, PIPELINE]);
        assert_eq!(
            kinds(heard, 7, PixelFormat::RGBA8Unorm),
            [Kind::WithoutWork]
        );
    }
}
