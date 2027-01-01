//! A render case as one function: the objects it makes, the command buffers it runs and the bytes
//! it reads back, in rows that stand apart.
//!
//! A [`Scene`] is a name and a `build` over a [`Bench`]. The suite calls `build` twice over: once
//! with no side, where every maker states its input to the case's fingerprint and answers a
//! placeholder, and once on a side, where it makes the object. One description so gives both the
//! inputs and the run, and an input a scene feeds cannot be left out of its fingerprint.
//!
//! A scene's work lies in rows ([`Bench::row`]). A call a side refuses ends its row alone: the row's
//! site holds the refusal as its own value, and the rows after it run. A handle's number reaches no
//! fingerprint.

use crate::allowance::Allowance;
use crate::buffer_texture::BufferTextureRequest;
use crate::case::{
    Abort, Answer, ArgumentSlot, Case, Handle, Input, MeshFunctions, MetalSource, PlaneTexture,
    SamplerSpec, Side, StageInput, SurfaceTexture, TargetUsage,
};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, OPENCL_C_TEXT, RUNTIME_TEXT};
use crate::function_facts::ConstantValue;
use crate::heap_query::{HeapBufferSpec, HeapSpec};
use crate::host_pages::HostBufferSpec;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor};
use crate::opencl_arguments::{OpenClArgument, OpenClDispatch, OpenClRange};
use crate::pipeline_facts::ComputeStateSpec;
use crate::recording::ShaderRef;
use crate::render::{
    CommitsAt, Dispatch, MeshPipelineSpec, OnQueue, Plane, Queued, ReadAt, Released,
    RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TargetSpec,
};
use crate::texture::TextureRequest;
use crate::texture_views::ViewRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use std::collections::BTreeMap;
use std::fmt::Debug;

/// A render case stated as one function.
pub struct Scene {
    pub name: &'static str,
    /// The scene's rows. It branches on nothing a side answers.
    pub build: fn(&mut Bench<'_>),
    /// The static notes the scene's work announces on the runtime, past the suite's native ones.
    pub notices: &'static [Degradation],
    /// The values another device may answer beside Metal's, each with what justifies it.
    pub alternatives: fn() -> Vec<Allowance>,
    /// What a run in parts deals the scene out by ([`Case::cost`]).
    pub cost: u32,
}

impl Scene {
    /// The scene `name` of `build`, whose work announces no note of its own.
    pub const fn new(name: &'static str, build: fn(&mut Bench<'_>)) -> Self {
        Self {
            name,
            build,
            notices: &[],
            alternatives: Vec::new,
            cost: 1,
        }
    }

    /// The scene that takes as long as `cost` common cases ([`Case::cost`]).
    #[must_use]
    pub const fn costing(mut self, cost: u32) -> Self {
        self.cost = cost;
        self
    }

    /// The scene whose work announces `notices`.
    #[must_use]
    pub const fn announcing(mut self, notices: &'static [Degradation]) -> Self {
        self.notices = notices;
        self
    }

    /// The scene whose sites may hold `alternatives` too.
    #[must_use]
    pub const fn or(mut self, alternatives: fn() -> Vec<Allowance>) -> Self {
        self.alternatives = alternatives;
        self
    }

    /// What the scene feeds its run, by calling `build` with no side.
    fn stated(&self) -> Result<Stated, String> {
        let mut stated = Stated::default();
        (self.build)(&mut Bench {
            on: On::Paper(&mut stated),
            libraries: BTreeMap::new(),
            row: String::new(),
            made: 0,
        });
        match stated.failed.take() {
            Some(why) => Err(why),
            None => Ok(stated),
        }
    }
}

impl Case for Scene {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let stated = self.stated()?;
        let mut shaders = Vec::new();
        for (name, entries) in &stated.entries {
            let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
            shaders.extend(Fixture::new(name).shaders(&entries)?);
        }
        for (name, entry) in &stated.open_cl {
            let texts = [RUNTIME_TEXT, OPENCL_C_TEXT];
            shaders.extend(Fixture::new(name).shaders_of(texts, &[entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(self.stated()?.inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        (self.notices.iter())
            .map(|kind| crate::replay::notice_allowance(kind.code()))
            .chain((self.alternatives)())
            .collect()
    }

    fn cost(&self) -> u32 {
        self.cost
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        on_side(side, sites, self.build);
        Ok(())
    }
}

/// What `build` observes on `side`.
pub fn on_side(side: &mut dyn Side, sites: &mut Sites, build: impl FnOnce(&mut Bench<'_>)) {
    build(&mut Bench {
        on: On::Side {
            side,
            sites,
            held: Vec::new(),
        },
        libraries: BTreeMap::new(),
        row: String::new(),
        made: 0,
    });
}

/// What a scene feeds its run.
#[derive(Default)]
struct Stated {
    inputs: Vec<Input>,
    /// The functions each fixture's pipelines name, in the order the scene names them.
    entries: BTreeMap<&'static str, Vec<String>>,
    /// The entry of each fixture of OpenCL C.
    open_cl: BTreeMap<&'static str, String>,
    failed: Option<String>,
}

/// The place where a row shows that it parts from the answer worked out beside the device, on a
/// machine that draws it no more ([`Bench::parted`]).
pub(crate) const PARTED: &str = "parted";

/// A row's word that it parted from the answer worked out beside the device on a machine that may
/// draw it many times over ([`Bench::parted`]).
pub struct Parted(());

#[cfg(test)]
impl Parted {
    /// That of a test, which draws on no device.
    pub(crate) fn of_a_test() -> Parted {
        Parted(())
    }
}

/// How many values lie ahead of the first in which `left` and `right`, printed, part, and a line of
/// each from that one on.
fn parting(left: &str, right: &str) -> Vec<String> {
    let same = (left.bytes().zip(right.bytes()))
        .take_while(|(left, right)| left == right)
        .count();
    let from = (left.as_bytes()[..same].iter())
        .rposition(|byte| b" [".contains(byte))
        .map_or(0, |at| at + 1);
    let ahead = left.as_bytes()[..from].iter().filter(|&&byte| byte == b',');
    let line = |all: &str| -> String {
        let shown = all.as_bytes()[from..].iter().take(120);
        shown.map(|&byte| char::from(byte)).collect()
    };
    vec![
        format!("behind {} values", ahead.count()),
        line(left),
        format!("worked out: {}", line(right)),
    ]
}

/// Lets go of what `kept` took past its first `from`. The handles of those name the first it ever took
/// from then on: no handle is another's again, and rows one after another leave one object of a pool
/// between them. How many it let go of.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn leaves_one<T: Clone>(kept: &mut [T], from: usize) -> usize {
    let [one, rest @ ..] = kept else {
        return 0;
    };
    let past = rest.get_mut(from.saturating_sub(1)..).unwrap_or_default();
    past.fill(one.clone());
    past.len()
}

/// Where a bench's calls go.
enum On<'a> {
    Paper(&'a mut Stated),
    Side {
        side: &'a mut dyn Side,
        sites: &'a mut Sites,
        /// The open row's sites.
        held: Vec<Node>,
    },
}

/// What a scene's `build` calls.
pub struct Bench<'a> {
    on: On<'a>,
    libraries: BTreeMap<&'static str, Handle>,
    row: String,
    /// The inputs the open row has stated, which name them.
    made: u32,
}

impl Bench<'_> {
    /// The row `name`: what `run` observes, or the refusal that ended it.
    pub fn row(&mut self, name: &str, run: impl FnOnce(&mut Self) -> Result<(), Abort>) {
        self.row = name.to_owned();
        self.made = 0;
        if let On::Side { .. } = self.on {
            crate::gpu_fault::begins(name);
        }
        let answer = run(self);
        match (&mut self.on, answer) {
            (On::Paper(_), Ok(())) => {}
            (On::Paper(stated), Err(why)) => {
                stated.failed = Some(format!("{name}: {}", why.stopped()));
            }
            (On::Side { sites, held, .. }, Ok(())) => {
                let mut row = Node::branch(name, Vec::new());
                row.children.append(held);
                sites.push(row);
            }
            (On::Side { sites, held, .. }, Err(why)) => {
                held.clear();
                sites.push(Node::leaf(name, Observed::value(why.failure.recorded())));
                if let Some(needs) = &why.failure.lacks {
                    sites.device_gap(name, needs.clone());
                }
            }
        }
    }

    /// [`Bench::row`] of a row that alone names what it makes, which a side may let go of once the row
    /// has ended: so a case of many rows holds on a Mac the objects of one at a time. There the row
    /// has an autorelease pool of its own too. Metal answers command buffers and encoders autoreleased,
    /// and without a pool each stands until the program ends.
    pub fn lone_row(&mut self, name: &str, run: impl FnOnce(&mut Self) -> Result<(), Abort>) {
        #[cfg(target_os = "macos")]
        objc2::rc::autoreleasepool(|_| self.row_let_go_of(name, run));
        #[cfg(not(target_os = "macos"))]
        self.row_let_go_of(name, run);
    }

    /// [`Bench::row`], and the side told where it begins and ends.
    fn row_let_go_of(&mut self, name: &str, run: impl FnOnce(&mut Self) -> Result<(), Abort>) {
        if let On::Side { side, .. } = &mut self.on {
            side.lone_row_begins();
        }
        self.row(name, run);
        if let On::Side { side, .. } = &mut self.on {
            side.lone_row_ends();
        }
    }

    /// State `bytes` as the row's next input, or answer `make`'s object on the side.
    fn make<T>(
        &mut self,
        what: &str,
        bytes: &[u8],
        placeholder: T,
        make: impl FnOnce(&mut dyn Side) -> Answer<T>,
    ) -> Result<T, Abort> {
        let at = format!("{}/{}:{what}", self.row, self.made);
        self.made += 1;
        match &mut self.on {
            On::Paper(stated) => {
                stated.inputs.push(Input::bytes(at, bytes));
                Ok(placeholder)
            }
            On::Side { side, .. } => make(&mut **side).map_err(|failure| Abort { at, failure }),
        }
    }

    /// The library of the committed fixture `name`, made once.
    pub fn library(&mut self, name: &'static str) -> Result<Handle, Abort> {
        if let Some(held) = self.libraries.get(name) {
            return Ok(*held);
        }
        let not_read = |why: String| Abort {
            at: name.to_owned(),
            failure: crate::case::Failure::named("FixtureNotRead", why),
        };
        let fixture = Fixture::new(name);
        let library = match &mut self.on {
            On::Paper(stated) => {
                for mut input in fixture.inputs().map_err(not_read)? {
                    input.name = format!("{}:{name}", input.name);
                    stated.inputs.push(input);
                }
                Handle(self.libraries.len() as u32)
            }
            On::Side { side, .. } => {
                let loaded = fixture.loaded().map_err(not_read)?;
                (side.library(&loaded.source())).map_err(|failure| Abort {
                    at: name.to_owned(),
                    failure,
                })?
            }
        };
        self.libraries.insert(name, library);
        Ok(library)
    }

    /// The library of the committed OpenCL C fixture `name`, made once.
    pub fn open_cl(&mut self, name: &'static str) -> Result<Handle, Abort> {
        if let Some(held) = self.libraries.get(name) {
            return Ok(*held);
        }
        let not_read = |why: String| Abort {
            at: name.to_owned(),
            failure: crate::case::Failure::named("FixtureNotRead", why),
        };
        let fixture = Fixture::new(name);
        let source = fixture.text(OPENCL_C_TEXT).map_err(not_read)?;
        let library = match &mut self.on {
            On::Paper(stated) => {
                let module = fixture.text(RUNTIME_TEXT).map_err(not_read)?;
                for (kind, text) in [("air", &module), ("open-cl", &source)] {
                    let at = format!("{kind}:{name}");
                    stated.inputs.push(Input::bytes(at, text.as_bytes()));
                }
                stated.open_cl.insert(name, open_cl_entry(name));
                Handle(self.libraries.len() as u32)
            }
            On::Side { side, .. } => {
                let bitcode = fixture.bitcode().map_err(not_read)?;
                (side.open_cl_source(&source, &bitcode)).map_err(|failure| Abort {
                    at: name.to_owned(),
                    failure,
                })?
            }
        };
        self.libraries.insert(name, library);
        Ok(library)
    }

    /// Emit at `name` the functions the library of the OpenCL C fixture `fixture` names.
    pub fn shows_open_cl_functions(
        &mut self,
        name: &str,
        fixture: &'static str,
    ) -> Result<(), Abort> {
        let library = self.open_cl(fixture)?;
        let facts = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.library_facts(library),
        };
        let facts = facts.map_err(|failure| self.stopped(name, failure))?;
        self.shows_value(name, Value::Lines(facts.function_names));
        Ok(())
    }

    /// Emit at `name` what the reflection of `fixture`'s kernel, in a pipeline of OpenCL mode, says
    /// of each binding.
    pub fn shows_open_cl_bindings(
        &mut self,
        name: &str,
        fixture: &'static str,
    ) -> Result<(), Abort> {
        let library = self.open_cl(fixture)?;
        let bindings = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.open_cl_bindings(library, &open_cl_entry(fixture)),
        };
        let bindings = bindings.map_err(|failure| self.stopped(name, failure))?;
        if let On::Side { held, .. } = &mut self.on {
            held.push(crate::function_bindings::bindings_node(name, &bindings));
        }
        Ok(())
    }

    /// Emit at `name` the most threads a threadgroup of `fixture`'s kernel takes, in a pipeline of
    /// OpenCL mode.
    pub fn shows_open_cl_max_threads(
        &mut self,
        name: &str,
        fixture: &'static str,
    ) -> Result<(), Abort> {
        let library = self.open_cl(fixture)?;
        let threads = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.open_cl_max_threads(library, &open_cl_entry(fixture)),
        };
        let threads = threads.map_err(|failure| self.stopped(name, failure))?;
        self.shows_value(name, Value::Uint(threads));
        Ok(())
    }

    /// `fixture`'s kernel over `range`, `arguments` bound in its order: the bytes each pointer's
    /// buffer holds after. `formats` are the images' data types and orders
    /// ([`OpenClDispatch::formats`]).
    pub fn open_cl_run(
        &mut self,
        fixture: &'static str,
        arguments: &[OpenClArgument],
        range: OpenClRange,
        formats: &[u32],
    ) -> Result<Vec<Vec<u8>>, Abort> {
        let library = self.open_cl(fixture)?;
        let mut words = range.words();
        words.extend(formats.iter().flat_map(|word| word.to_le_bytes()));
        for argument in arguments {
            words.extend(argument.words());
        }
        let before = (arguments.iter())
            .filter_map(|argument| match argument {
                OpenClArgument::Pointer(bytes) => Some(bytes.clone()),
                _ => None,
            })
            .collect();
        self.make("open-cl-dispatch", &words, before, |side| {
            side.open_cl_dispatch(
                library,
                &OpenClDispatch {
                    entry: &open_cl_entry(fixture),
                    arguments,
                    range,
                    formats,
                },
            )
        })
    }

    /// The end of the row at `name` for `failure`.
    fn stopped(&self, name: &str, failure: crate::case::Failure) -> Abort {
        Abort {
            at: format!("{}/{name}", self.row),
            failure,
        }
    }

    /// Note that a pipeline runs `entries` of `fixture`, or an encoder is made from them.
    fn runs(&mut self, fixture: &'static str, entries: String) {
        if let On::Paper(stated) = &mut self.on {
            let held = stated.entries.entry(fixture).or_default();
            if !held.contains(&entries) {
                held.push(entries);
            }
        }
    }

    /// Note that a pipeline runs `stage`, a function of `fixture` where it names no library.
    fn runs_stage(&mut self, (fixture, library): (&'static str, Handle), stage: StageFunction<'_>) {
        let of = stage.library.unwrap_or(library);
        let named = (self.libraries.iter()).find_map(|(name, held)| (*held == of).then_some(*name));
        self.runs(named.unwrap_or(fixture), stage.entry.to_owned());
    }

    /// The mesh render pipeline `spec`, its functions as [`Bench::pipeline`]'s.
    pub fn mesh_pipeline_of(
        &mut self,
        fixture: &'static str,
        spec: &MeshPipelineSpec<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        for stage in spec.stages() {
            self.runs_stage((fixture, library), stage);
        }
        self.make("mesh-render-pipeline", &spec.words(), Handle(0), |side| {
            side.mesh_render_pipeline(library, spec)
        })
    }

    /// The render pipeline `spec` of `fixture`'s functions, but for a stage that names the library
    /// of another ([`Bench::library`]).
    pub fn pipeline(
        &mut self,
        fixture: &'static str,
        spec: &RenderPipelineSpec<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        for stage in [Some(spec.vertex), spec.fragment].into_iter().flatten() {
            self.runs_stage((fixture, library), stage);
        }
        self.make("render-pipeline", &spec.words(), Handle(0), |side| {
            side.render_pipeline(library, spec)
        })
    }

    /// Emit at `name` what the reflection of the render pipeline `spec` of `fixture`'s functions
    /// says of each stage's bindings.
    pub fn shows_pipeline_bindings(
        &mut self,
        name: &str,
        fixture: &'static str,
        spec: &RenderPipelineSpec<'_>,
    ) -> Result<(), Abort> {
        let library = self.library(fixture)?;
        for stage in [Some(spec.vertex), spec.fragment].into_iter().flatten() {
            self.runs(fixture, stage.entry.to_owned());
        }
        let reflection = self.make("pipeline-bindings", &spec.words(), None, |side| {
            side.render_pipeline_bindings(library, spec).map(Some)
        })?;
        if let (Some(reflection), On::Side { held, .. }) = (reflection, &mut self.on) {
            held.push(reflection.node(name));
        }
        Ok(())
    }

    /// The mesh render pipeline of `fixture`'s `functions`.
    pub fn mesh_pipeline(
        &mut self,
        fixture: &'static str,
        functions: &MeshFunctions<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        let words = self.mesh_words(fixture, functions);
        self.make("mesh-pipeline", &words, Handle(0), |side| {
            side.mesh_pipeline(library, functions)
        })
    }

    /// The words `functions` of `fixture` fingerprint as, each noted as run.
    fn mesh_words(&mut self, fixture: &'static str, functions: &MeshFunctions<'_>) -> Vec<u8> {
        let MeshFunctions {
            object,
            mesh,
            fragment,
            attachments,
            depth,
            constants,
        } = *functions;
        let mut words = attachments.to_le_bytes().to_vec();
        words.push(u8::from(depth));
        for entry in [object, Some(mesh), Some(fragment)].into_iter().flatten() {
            self.runs(fixture, entry.to_owned());
            words.extend(entry.as_bytes());
            words.push(0);
        }
        for value in constants.unwrap_or_default() {
            words.extend(value.words());
        }
        words
    }

    /// Emit whether the side makes the render pipeline `spec` of `fixture`'s functions, and answer
    /// the state where it does. Metal's refusal and ours name their reasons apart, so the site holds
    /// the fact alone.
    pub fn whether_made(
        &mut self,
        name: &str,
        fixture: &'static str,
        spec: &RenderPipelineSpec<'_>,
    ) -> Result<Option<Handle>, Abort> {
        match self.pipeline(fixture, spec) {
            Ok(state) => {
                self.shows_value(name, Value::Bool(true));
                Ok(Some(state))
            }
            Err(why) if why.failure.lacks.is_some() || why.at == fixture => Err(why),
            Err(_) => {
                self.shows_value(name, Value::Bool(false));
                Ok(None)
            }
        }
    }

    /// The compute pipeline of `fixture`'s kernel `entry`.
    pub fn kernel(&mut self, fixture: &'static str, entry: &str) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        self.make("compute-pipeline", entry.as_bytes(), Handle(0), |side| {
            side.compute_pipeline(library, entry)
        })
    }

    /// The compute pipeline `spec` describes of `fixture`'s kernel.
    pub fn kernel_described(
        &mut self,
        fixture: &'static str,
        spec: &ComputeStateSpec<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, spec.entry.to_owned());
        self.make("compute-pipeline-of", &spec.words(), Handle(0), |side| {
            side.compute_pipeline_with_descriptor(library, spec)
        })
    }

    /// Emit at `name` the `requiredThreadsPerThreadgroup` of the compute pipeline `state`.
    pub fn shows_required_threads(&mut self, name: &str, state: Handle) -> Result<(), Abort> {
        let facts = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.compute_pipeline_facts(state, [1; 3]),
        };
        let facts = facts.map_err(|failure| self.stopped(name, failure))?;
        let required = facts.required_threads_per_threadgroup.map(Value::Uint);
        self.shows_value(name, Value::List(required.to_vec()));
        Ok(())
    }

    /// [`Bench::kernel`] of `entry` made with `constants`, as Metal asks of a function whose library
    /// declares any it reaches.
    pub fn kernel_with(
        &mut self,
        fixture: &'static str,
        entry: &str,
        constants: &[ConstantValue],
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        let mut words = entry.as_bytes().to_vec();
        for value in constants {
            words.extend(value.words());
        }
        let what = "compute-pipeline-with-constants";
        self.make(what, &words, Handle(0), |side| {
            side.compute_pipeline_with_constants(library, entry, constants)
        })
    }

    /// The compute pipeline of `fixture`'s kernel `entry` whose `stageInputDescriptor` is
    /// `stage_input`.
    pub fn kernel_fetching(
        &mut self,
        (fixture, entry): (&'static str, &str),
        stage_input: &StageInput,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        let words = format!("{entry} {stage_input:?}");
        let what = "compute-pipeline-fetching";
        self.make(what, words.as_bytes(), Handle(0), |side| {
            side.compute_pipeline_with_stage_input(library, entry, stage_input)
        })
    }

    /// The compute pipeline of `fixture`'s kernel `entry` whose descriptor sets
    /// `supportIndirectCommandBuffers`.
    pub fn kernel_for_commands(
        &mut self,
        fixture: &'static str,
        entry: &str,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        let what = "compute-pipeline-for-commands";
        self.make(what, entry.as_bytes(), Handle(0), |side| {
            side.compute_pipeline_for_commands(library, entry, None)
        })
    }

    /// [`Bench::kernel_for_commands`] whose `[[stage_in]]` attributes `stage_input` lays out.
    pub fn kernel_for_commands_fetching(
        &mut self,
        fixture: &'static str,
        entry: &str,
        stage_input: &StageInput,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        let words = format!("{entry} {stage_input:?}");
        let what = "compute-pipeline-for-commands";
        self.make(what, words.as_bytes(), Handle(0), |side| {
            side.compute_pipeline_for_commands(library, entry, Some(stage_input))
        })
    }

    /// [`Bench::mesh_pipeline`] whose descriptor sets `supportIndirectCommandBuffers`.
    pub fn mesh_pipeline_for_commands(
        &mut self,
        fixture: &'static str,
        functions: &MeshFunctions<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
        let words = self.mesh_words(fixture, functions);
        let what = "mesh-pipeline-for-commands";
        self.make(what, &words, Handle(0), |side| {
            side.mesh_pipeline_for_commands(library, functions)
        })
    }

    /// Emit at `name` whether the side makes the state `make` asks for: the fact alone, as
    /// [`Bench::whether_made`] does.
    pub fn shows_whether_made(
        &mut self,
        name: &str,
        make: impl FnOnce(&mut Self) -> Result<Handle, Abort>,
    ) -> Result<(), Abort> {
        match make(self) {
            Ok(_) => self.shows_value(name, Value::Bool(true)),
            Err(why) if why.failure.lacks.is_some() => return Err(why),
            Err(_) => self.shows_value(name, Value::Bool(false)),
        }
        Ok(())
    }

    /// The argument buffer of `slots`, eight bytes each.
    pub fn arguments(&mut self, slots: &[ArgumentSlot]) -> Result<Handle, Abort> {
        self.make("argument-buffer", &slot_words(slots), Handle(0), |side| {
            side.argument_buffer(slots)
        })
    }

    /// Emit at `name` the `encodedLength` of the encoder `entry` of `fixture` makes of the argument
    /// buffer at `index`.
    pub fn shows_encoded_length(
        &mut self,
        name: &str,
        fixture: &'static str,
        entry: &str,
        index: u32,
    ) -> Result<(), Abort> {
        let library = self.library(fixture)?;
        self.runs(fixture, entry.to_owned());
        let length = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.argument_buffer_length(library, entry, index),
        };
        let length = length.map_err(|failure| self.stopped(name, failure))?;
        self.shows_value(name, Value::Uint(length));
        Ok(())
    }

    /// The depth/stencil state `spec`.
    pub fn depth_state(&mut self, spec: &DepthStencilDescriptor) -> Result<Handle, Abort> {
        let words = state_words(spec);
        self.make("depth-stencil-state", &words, Handle(0), |side| {
            side.depth_stencil_state(spec)
        })
    }

    /// A shared buffer of `bytes`.
    pub fn buffer(&mut self, bytes: &[u8]) -> Result<Handle, Abort> {
        self.make("buffer", bytes, Handle(0), |side| side.buffer(bytes))
    }

    /// A shared buffer of `words`.
    pub fn words(&mut self, words: &[u32]) -> Result<Handle, Abort> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.buffer(&bytes)
    }

    /// A shared buffer of `floats`.
    pub fn floats(&mut self, floats: &[f32]) -> Result<Handle, Abort> {
        let words: Vec<u32> = floats.iter().map(|value| value.to_bits()).collect();
        self.words(&words)
    }

    /// A shared buffer of `length` zeros.
    pub fn zeroed(&mut self, length: usize) -> Result<Handle, Abort> {
        let words = (length as u64).to_le_bytes();
        self.make("zeroed", &words, Handle(0), |side| {
            side.zeroed_buffer(length)
        })
    }

    /// A managed buffer of `bytes`, written by the host and named by `didModifyRange:`.
    pub fn managed(&mut self, bytes: &[u8]) -> Result<Handle, Abort> {
        let length = bytes.len();
        let words = (length as u64).to_le_bytes();
        let buffer = self.make("managed", &words, Handle(0), |side| {
            side.managed_buffer(length)
        })?;
        self.render(&[RenderWork::ModifyBuffer {
            buffer,
            offset: 0,
            bytes: bytes.to_vec(),
        }])?;
        Ok(buffer)
    }

    /// A shared buffer over pages of the host's (`newBufferWithBytesNoCopy:`).
    pub fn over_pages(&mut self, spec: &HostBufferSpec) -> Result<Handle, Abort> {
        self.make("host-buffer", &spec.words(), Handle(0), |side| {
            side.host_buffer(spec)
        })
    }

    /// A private buffer of `length` bytes, which commands alone write and read.
    pub fn private(&mut self, length: usize) -> Result<Handle, Abort> {
        let words = (length as u64).to_le_bytes();
        self.make("private", &words, Handle(0), |side| {
            side.private_buffer(length)
        })
    }

    /// The render target `spec`.
    pub fn target(&mut self, spec: &TargetSpec) -> Result<Handle, Abort> {
        self.make("target", &spec.words(), Handle(0), |side| side.target(spec))
    }

    /// The texture `request`.
    pub fn texture(&mut self, request: &TextureRequest<'_>) -> Result<Handle, Abort> {
        self.make("texture", &request.words(), Handle(0), |side| {
            side.texture(request)
        })
    }

    /// The texture `request` over a buffer of its own, by whether it is made: the handle names
    /// nothing.
    pub fn buffer_texture(&mut self, request: &BufferTextureRequest) -> Result<Handle, Abort> {
        self.make("buffer-texture", &request.words(), Handle(0), |side| {
            side.buffer_texture(request).map(|_| Handle(0))
        })
    }

    /// The texture over one plane of the surface `spec` lays out.
    pub fn surface_texture(&mut self, spec: &SurfaceTexture) -> Result<Handle, Abort> {
        let mut words = spec.ostype.to_vec();
        words.push(spec.planar.into());
        for plane in &spec.planes {
            words.extend(plane.format.as_raw().to_le_bytes());
            words.extend(plane.size.map(u32::to_le_bytes).concat());
            let laid = [plane.texel, plane.offset, plane.bytes_per_row];
            words.extend(laid.map(u64::to_le_bytes).concat());
        }
        words.extend(spec.length.to_le_bytes());
        words.extend(spec.plane.to_le_bytes());
        words.extend(spec.rendered.then_some(1));
        words.extend(spec.viewed.then_some(2));
        self.make("surface-texture", &words, Handle(0), |side| {
            side.surface_texture(spec)
        })
    }

    /// A texture over the planes of the surface that `buffer` stands for, which a pass attaches and
    /// shaders read ([`Side::plane_target`]).
    pub fn plane_target(&mut self, buffer: Handle, over: &PlaneTexture) -> Result<Handle, Abort> {
        self.make("plane-target", &plane_words(over), Handle(0), |side| {
            side.plane_target(buffer, over, TargetUsage::RenderTarget)
        })
    }

    /// A texture over the planes of the surface that `buffer` stands for, which shaders read
    /// ([`Side::plane_texture`]).
    pub fn plane_texture(&mut self, buffer: Handle, over: &PlaneTexture) -> Result<Handle, Abort> {
        self.make("plane-texture", &plane_words(over), Handle(0), |side| {
            side.plane_texture(buffer, over)
        })
    }

    /// Emit at `name` every byte of the surface `target` lies over
    /// ([`Side::read_plane`]), `across` a row.
    pub fn shows_surface(&mut self, name: &str, target: Handle, across: u32) -> Result<(), Abort> {
        let bytes = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.read_plane(target),
        };
        let bytes = bytes.map_err(|failure| self.stopped(name, failure))?;
        self.shows(name, bytes, Element::U8, across);
        Ok(())
    }

    /// The heap `spec`.
    pub fn heap(&mut self, spec: &HeapSpec) -> Result<Handle, Abort> {
        self.make("heap", &spec.words(), Handle(0), |side| side.heap(spec))
    }

    /// A buffer of `length` bytes at `offset` of the placement heap `heap`.
    pub fn heap_buffer(&mut self, heap: Handle, offset: u64, length: u64) -> Result<Handle, Abort> {
        let words = [offset, length].map(u64::to_le_bytes).concat();
        self.make("heap-buffer", &words, Handle(0), |side| {
            side.heap_buffer(heap, &HeapBufferSpec::at(offset, length))
        })
    }

    /// A new fence.
    pub fn fence(&mut self) -> Result<Handle, Abort> {
        self.make("fence", &[], Handle(0), |side| side.fence())
    }

    /// The view `request` of `texture`.
    pub fn view(&mut self, texture: Handle, request: &ViewRequest) -> Result<Handle, Abort> {
        self.make("view", &request.words(), Handle(0), |side| {
            side.texture_view(texture, request)
        })
    }

    /// The sampler state `spec`.
    pub fn sampler(&mut self, spec: &SamplerSpec) -> Result<Handle, Abort> {
        self.make("sampler", &spec.words(), Handle(0), |side| {
            side.sampler(spec)
        })
    }

    /// The indirect command buffer of `descriptor`, its commands encoded by the host. A step the side
    /// refused ends the row.
    pub fn commands(
        &mut self,
        descriptor: &IcbDescriptor,
        commands: &[EncodedCommand],
    ) -> Result<Handle, Abort> {
        let mut words = descriptor.words();
        for command in commands {
            words.extend(command.words());
        }
        self.make("indirect-commands", &words, Handle(0), |side| {
            let made = side.indirect_command_buffer(descriptor, commands)?;
            match made.refused.into_iter().flatten().flatten().next() {
                Some(failure) => Err(failure),
                None => Ok(made.commands),
            }
        })
    }

    /// `resetWithRange:` of `count` commands of an indirect command buffer from `first`, which the host
    /// makes at once.
    pub fn reset_commands(
        &mut self,
        commands: Handle,
        first: u32,
        count: u32,
    ) -> Result<(), Abort> {
        let range = [first, count];
        let words: Vec<u8> = range.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.make("reset-commands", &words, (), |side| {
            side.reset_indirect_commands(commands, first.into(), count.into())
        })
    }

    /// Emit at `name` the `size` of an indirect command buffer: the commands it holds.
    pub fn shows_command_count(&mut self, name: &str, commands: Handle) -> Result<(), Abort> {
        let size = match &mut self.on {
            On::Paper(_) => return Ok(()),
            On::Side { side, .. } => side.indirect_commands_size(commands),
        };
        let size = size.map_err(|failure| self.stopped(name, failure))?;
        self.shows_value(name, Value::Uint(size));
        Ok(())
    }

    /// One command buffer of `work`, committed and waited for: a piece the side refused ends the
    /// row, and so does a status other than `Completed`.
    pub fn render(&mut self, work: &[RenderWork]) -> Result<(), Abort> {
        let (status, error) = self.ending(work)?;
        self.completed(&status, error)
    }

    /// One command buffer of one serial compute pass of `steps`, committed and waited for, ending the
    /// row as [`Bench::render`] does.
    pub fn compute(&mut self, steps: &[ComputeStep]) -> Result<(), Abort> {
        self.compute_pass("compute-pass", Dispatching::Serial, steps)
    }

    /// One command buffer of one compute pass of `steps`, dispatched as `dispatching` says, ending the
    /// row as [`Bench::render`] does.
    pub fn compute_as(
        &mut self,
        dispatching: Dispatching,
        steps: &[ComputeStep],
    ) -> Result<(), Abort> {
        self.compute_pass("compute", dispatching, steps)
    }

    /// The compute pass of `steps` the row states as `what`.
    fn compute_pass(
        &mut self,
        what: &str,
        dispatching: Dispatching,
        steps: &[ComputeStep],
    ) -> Result<(), Abort> {
        let pass = ComputePass { dispatching, steps };
        let ended = (Value::Absent, None);
        let (status, error) = self.make(what, &pass.words(), ended, |side| {
            let outcome = side.compute_pass(&pass)?;
            match outcome.first_refusal() {
                Some((_, failure)) => Err(failure.clone()),
                None => Ok((outcome.status, outcome.error)),
            }
        })?;
        self.completed(&status, error)
    }

    /// Ends the row where a command buffer's `status` is another than `Completed`.
    fn completed(&self, status: &Value, error: Option<Value>) -> Result<(), Abort> {
        if matches!(self.on, On::Paper(_)) || *status == Value::unit_variant("Completed") {
            return Ok(());
        }
        Err(Abort {
            at: format!("{}/render", self.row),
            failure: crate::case::Failure::named(
                "NotCompleted",
                format!("{status:?}, the error {error:?}"),
            ),
        })
    }

    /// A command buffer for each of `queued`, committed in their order with none waited for between
    /// ([`Side::render_on_queues`]): a piece the side refused ends the row, and so does a status other
    /// than `Completed`.
    pub fn render_on_queues(&mut self, queued: &[Queued]) -> Result<(), Abort> {
        self.queued(&on_queues(queued), CommitsAt::AfterTheLast)
    }

    /// [`Bench::render_on_queues`] with each command buffer committed as soon as it is encoded: what
    /// the host writes among the work of a later one is written while the earlier ones may run, so a
    /// case writes nothing they use, but what they use behind a wait for a value the host sets
    /// ([`RenderWork::SetEvent`]) once it is written. A command buffer may wait for one before it,
    /// or for such a value, alone.
    pub fn render_as_encoded(&mut self, queued: &[Queued]) -> Result<(), Abort> {
        self.queued(&on_queues(queued), CommitsAt::AsEncoded)
    }

    /// [`Bench::render_on_queues`] with each command buffer's place taken first, in their order, and
    /// their work encoded and committed from the last to the first ([`CommitsAt::FromTheLast`]).
    pub fn render_from_the_last(&mut self, queued: &[Queued]) -> Result<(), Abort> {
        self.queued(&on_queues(queued), CommitsAt::FromTheLast)
    }

    /// Command buffers of any number of queues, committed as `commits` says
    /// ([`Side::render_on_queues`]).
    pub fn queued(&mut self, queued: &[OnQueue<'_>], commits: CommitsAt) -> Result<(), Abort> {
        let mut words = match commits {
            CommitsAt::AfterTheLast => Vec::new(),
            CommitsAt::AsEncoded => b"committed-as-encoded".to_vec(),
            CommitsAt::FromTheLast => b"committed-from-the-last".to_vec(),
        };
        for OnQueue { queue, work } in queued {
            words.push(*queue as u8);
            words.extend((work.len() as u32).to_le_bytes());
            for piece in *work {
                piece_words(piece, &mut words);
            }
        }
        let outcomes = self.make("render-on-queues", &words, Vec::new(), |side| {
            let mut ended = Vec::new();
            for outcome in side.render_on_queues(queued, commits)? {
                match outcome.refused.into_iter().flatten().next() {
                    Some(failure) => return Err(failure),
                    None => ended.push((outcome.status, outcome.error)),
                }
            }
            Ok(ended)
        })?;
        for (status, error) in outcomes {
            self.completed(&status, error)?;
        }
        Ok(())
    }

    /// One command buffer of `work`, committed and waited for: its status and its error.
    pub fn ending(&mut self, work: &[RenderWork]) -> Result<(Value, Option<Value>), Abort> {
        let mut words = Vec::new();
        for piece in work {
            piece_words(piece, &mut words);
        }
        let none = (Value::Absent, None);
        let at = format!("{}/render", self.row);
        self.make("render", &words, none, |side| {
            let outcome = side.render(work)?;
            match outcome.refused.into_iter().flatten().next() {
                Some(failure) => Err(failure),
                None => Ok((outcome.status, outcome.error)),
            }
        })
        .map_err(|why| Abort { at, ..why })
    }

    /// Whether the case runs on a side, whose answers [`Bench::read`] gives.
    pub fn has_a_side(&self) -> bool {
        matches!(self.on, On::Side { .. })
    }

    /// A row drawn by lot left `left`, where the answer worked out beside the device is `right`'s, or
    /// none is: whether the two part, and the row may shrink itself to what the wrong answer needs.
    ///
    /// That draws the row many times over and keeps every try's objects. A Mac that records does not
    /// do that, as its one GPU also draws its screen: there the row shows at `parted` where the two
    /// part first and what each holds, and is drawn no more.
    pub fn parted<T: PartialEq + Debug>(
        &mut self,
        left: &T,
        right: impl FnOnce() -> Option<T>,
    ) -> Option<Parted> {
        self.parted_on(std::env::consts::OS, left, right)
    }

    /// [`Bench::parted`] on a machine of the operating system `os`.
    pub(crate) fn parted_on<T: PartialEq + Debug>(
        &mut self,
        os: &str,
        left: &T,
        right: impl FnOnce() -> Option<T>,
    ) -> Option<Parted> {
        let On::Side { held, .. } = &mut self.on else {
            return None;
        };
        let right = right().filter(|right| right != left)?;
        if os != "macos" {
            return Some(Parted(()));
        }
        if !held.iter().any(|node| node.name == PARTED) {
            let lines = Value::Lines(parting(&format!("{left:x?}"), &format!("{right:x?}")));
            held.push(Node::leaf(PARTED, Observed::value(lines)));
        }
        None
    }

    /// The first `length` bytes of `buffer`, which are zeros where there is no side.
    pub fn read(&mut self, buffer: Handle, length: usize) -> Result<Vec<u8>, Abort> {
        match &mut self.on {
            On::Paper(_) => Ok(vec![0; length]),
            On::Side { side, .. } => {
                (side.read_buffer(buffer, 0, length)).map_err(|failure| Abort {
                    at: format!("{}/read", self.row),
                    failure,
                })
            }
        }
    }

    /// The command buffers after this are of the device's other queue ([`Side::other_queue`]).
    pub fn on_the_other_queue(&mut self) -> Result<(), Abort> {
        self.make("other-queue", &[], (), |side| side.other_queue())
    }

    /// Emit at `name` of the row what `getBytes:` reads of level 0 of `texture`, `size` texels of
    /// `lanes` `element`s.
    pub fn shows_host_texels(
        &mut self,
        name: &str,
        texture: Handle,
        size: [u32; 2],
        element: Element,
        lanes: u32,
    ) -> Result<(), Abort> {
        let pitch = size[0] * lanes * element.size();
        let before = vec![0; (pitch * size[1]) as usize];
        let texels = self.make("get-bytes", &pitch.to_le_bytes(), Vec::new(), |side| {
            side.read_texture_over(texture, size, pitch, &before)
        })?;
        self.shows(name, texels, element, size[0] * lanes);
        Ok(())
    }

    /// [`Bench::shows_host_texels`] of the level and slice `at` names.
    pub fn shows_host_slice(
        &mut self,
        name: &str,
        (texture, at): (Handle, ReadAt),
        size: [u32; 2],
        element: Element,
        lanes: u32,
    ) -> Result<(), Abort> {
        let texels = self.host_slice((texture, at), size, size[0] * lanes * element.size())?;
        self.shows(name, texels, element, size[0] * lanes);
        Ok(())
    }

    /// The bytes `getBytes:` answers of `size` texels of the level and slice `at` names, `pitch` a
    /// row.
    pub fn host_slice(
        &mut self,
        (texture, at): (Handle, ReadAt),
        size: [u32; 2],
        pitch: u32,
    ) -> Result<Vec<u8>, Abort> {
        let mut words = at.words();
        words.extend(pitch.to_le_bytes());
        self.make("get-bytes-of-slice", &words, Vec::new(), |side| {
            side.read_texture_slice(texture, at, size, pitch)
        })
    }

    /// Emit `value` at `name` of the row.
    pub fn shows_value(&mut self, name: &str, value: Value) {
        if let On::Side { held, .. } = &mut self.on {
            held.push(Node::leaf(name, Observed::value(value)));
        }
    }

    /// Emit `bytes` at `name` of the row, as rows of `across` elements of `element`.
    pub fn shows(&mut self, name: &str, bytes: Vec<u8>, element: Element, across: u32) {
        if let On::Side { held, .. } = &mut self.on {
            let pitch = across * element.size();
            let rows = bytes.len() as u32 / pitch;
            let layout = ByteLayout::rows(rows, element, across, pitch, Gaps::Ignored);
            held.push(Node::leaf(name, Observed::bytes(bytes, layout)));
        }
    }

    /// Level 0 of the 2D texture `texture`, `size` texels of `lanes` `element`s, copied out in a
    /// command buffer of its own.
    pub fn texels(
        &mut self,
        texture: Handle,
        size: [u32; 2],
        element: Element,
        lanes: u32,
    ) -> Result<Vec<u8>, Abort> {
        self.texels_at(texture, (ReadAt::BASE, Plane::Whole), size, element, lanes)
    }

    /// [`Bench::texels`] of another level, slice or plane.
    pub fn texels_at(
        &mut self,
        texture: Handle,
        (at, plane): (ReadAt, Plane),
        size: [u32; 2],
        element: Element,
        lanes: u32,
    ) -> Result<Vec<u8>, Abort> {
        let row_pitch = size[0] * lanes * element.size();
        let length = (row_pitch * size[1]) as usize;
        let into = self.zeroed(length)?;
        self.render(&[RenderWork::ReadTexture {
            texture,
            into,
            offset: 0,
            row_pitch,
            size,
            plane,
            at,
        }])?;
        self.read(into, length)
    }

    /// Emit level 0 of `texture` at `name` of the row ([`Bench::texels`]).
    pub fn shows_texels(
        &mut self,
        name: &str,
        texture: Handle,
        size: [u32; 2],
        element: Element,
        lanes: u32,
    ) -> Result<(), Abort> {
        let texels = self.texels(texture, size, element, lanes)?;
        self.shows(name, texels, element, size[0] * lanes);
        Ok(())
    }

    /// The `length` bytes `fixture`'s kernel `entry` writes to buffer 1 from `texture` over a grid
    /// of `size`, in a command buffer of its own.
    pub fn read_by(
        &mut self,
        (fixture, entry): (&'static str, &str),
        texture: Handle,
        size: [u32; 2],
        length: usize,
    ) -> Result<Vec<u8>, Abort> {
        let pipeline = self.kernel(fixture, entry)?;
        let spare = self.zeroed(16)?;
        let into = self.zeroed(length)?;
        self.render(&[RenderWork::Dispatch(Dispatch {
            pipeline,
            buffers: vec![(spare, 0), (into, 0)],
            textures: vec![texture],
            grid: [size[0], size[1], 1],
            threads: [1, 1, 1],
        })])?;
        self.read(into, length)
    }
}

/// The name Metal's compiler gives the kernel of the OpenCL C fixture `name`, which is the file's.
fn open_cl_entry(name: &str) -> String {
    let kernel = name.rsplit('/').next().unwrap_or(name);
    format!("__entry_{kernel}")
}

/// The words a depth/stencil state fingerprints as.
fn state_words(state: &DepthStencilDescriptor) -> Vec<u8> {
    let mut words = vec![
        state.depth_compare_function.as_raw(),
        u32::from(state.depth_write_enabled),
    ];
    for face in [&state.front_face_stencil, &state.back_face_stencil] {
        words.extend([
            face.stencil_compare_function.as_raw(),
            face.stencil_failure_operation.as_raw(),
            face.depth_failure_operation.as_raw(),
            face.depth_stencil_pass_operation.as_raw(),
            face.read_mask,
            face.write_mask,
        ]);
    }
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The words a texture over a surface's planes fingerprints as.
fn plane_words(over: &PlaneTexture) -> Vec<u8> {
    let mut words = over.ostype.unwrap_or_default().to_vec();
    for word in [over.format, over.size[0], over.size[1], over.plane] {
        words.extend(word.to_le_bytes());
    }
    for (offset, bytes_per_row) in over.planes {
        words.extend(offset.to_le_bytes());
        words.extend(bytes_per_row.to_le_bytes());
    }
    words.extend(format!("{:?}", over.conversion).bytes());
    words
}

/// Each of `queued` as the sides take it.
fn on_queues(queued: &[Queued]) -> Vec<OnQueue<'_>> {
    queued.iter().map(Queued::on_queue).collect()
}

/// What the slots of an argument buffer say but for which objects they name.
fn slot_words(slots: &[ArgumentSlot]) -> Vec<u8> {
    let mut words = Vec::new();
    for slot in slots {
        let (kind, word) = match *slot {
            ArgumentSlot::Texture(_) => (0, 0),
            ArgumentSlot::Sampler(_) => (1, 0),
            ArgumentSlot::Address { buffer: _, offset } => (2, offset),
            ArgumentSlot::Plain(word) => (3, word),
            ArgumentSlot::Commands(_) => (4, 0),
            ArgumentSlot::RenderPipeline(_) => (5, 0),
            ArgumentSlot::ComputePipeline(_) => (6, 0),
        };
        words.push(kind);
        words.extend(word.to_le_bytes());
    }
    words
}

/// The words `piece` fingerprints as: its call, and everything it states but the handles.
fn piece_words(piece: &RenderWork, words: &mut Vec<u8>) {
    words.extend(piece.call().as_bytes());
    match piece {
        RenderWork::Pass(pass) => words.extend(pass.words()),
        RenderWork::ReadTexture {
            texture: _,
            into: _,
            offset,
            row_pitch,
            size,
            plane,
            at,
        } => {
            words.extend(offset.to_le_bytes());
            for number in [*row_pitch, size[0], size[1]] {
                words.extend(number.to_le_bytes());
            }
            words.extend(format!("{plane:?}").as_bytes());
            words.extend(at.words());
        }
        RenderWork::WriteTexture {
            from: _,
            offset,
            row_pitch,
            size,
            texture: _,
        } => {
            words.extend(offset.to_le_bytes());
            for number in [*row_pitch, size[0], size[1]] {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::WriteTextureAt {
            from: _,
            offset,
            row_pitch,
            size,
            texture: _,
            origin,
        } => {
            words.extend(offset.to_le_bytes());
            for number in [*row_pitch, size[0], size[1], origin[0], origin[1]] {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::WriteTexturePlane {
            from: _,
            offset,
            row_pitch,
            size,
            texture: _,
            plane,
            at,
        } => {
            words.extend(offset.to_le_bytes());
            for number in [*row_pitch, size[0], size[1]] {
                words.extend(number.to_le_bytes());
            }
            words.extend(format!("{plane:?}").as_bytes());
            words.extend(at.words());
        }
        RenderWork::CopyTexture {
            from: _,
            from_origin,
            size,
            into: _,
            into_origin,
        } => {
            for number in from_origin.iter().chain(size).chain(into_origin) {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::Blit(pass) => words.extend(pass.words()),
        RenderWork::GenerateMipmaps(_) => {}
        RenderWork::WaitForEvent(value)
        | RenderWork::SignalEvent(value)
        | RenderWork::SetEvent(value) => {
            words.extend(value.to_le_bytes());
        }
        RenderWork::WaitForEventAt { event, value }
        | RenderWork::SignalEventAt { event, value } => {
            words.extend((*event as u32).to_le_bytes());
            words.extend(value.to_le_bytes());
        }
        RenderWork::Compute { dispatching, steps } => {
            let pass = ComputePass {
                dispatching: *dispatching,
                steps,
            };
            words.extend(pass.words());
        }
        RenderWork::Dispatch(dispatch) => {
            for (_, offset) in &dispatch.buffers {
                words.extend(offset.to_le_bytes());
            }
            words.extend((dispatch.textures.len() as u32).to_le_bytes());
            for axis in dispatch.grid.iter().chain(&dispatch.threads) {
                words.extend(axis.to_le_bytes());
            }
        }
        RenderWork::CopyBuffer {
            from: _,
            from_offset,
            into: _,
            into_offset,
            length,
        } => {
            for number in [from_offset, into_offset, length] {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::FillBuffer {
            buffer: _,
            offset,
            length,
            value,
        } => {
            for number in [offset, length] {
                words.extend(number.to_le_bytes());
            }
            words.push(*value);
        }
        RenderWork::ModifyBuffer {
            buffer: _,
            offset,
            bytes,
        } => {
            for number in [*offset, bytes.len() as u64] {
                words.extend(number.to_le_bytes());
            }
            words.extend(bytes);
        }
        RenderWork::WriteArguments { buffer: _, slots } => words.extend(slot_words(slots)),
        RenderWork::ReplaceRegion {
            texture: _,
            origin,
            size,
            row_pitch,
            bytes,
        } => {
            for number in origin.iter().chain(size).chain([row_pitch]) {
                words.extend(number.to_le_bytes());
            }
            words.extend(bytes);
        }
        RenderWork::ReplaceSlice {
            texture: _,
            at,
            size,
            row_pitch,
            bytes,
        } => {
            words.extend(at.words());
            for number in size.iter().chain([row_pitch]) {
                words.extend(number.to_le_bytes());
            }
            words.extend(bytes);
        }
        RenderWork::SynchronizeTexture(_) => {}
        RenderWork::Fenced(fenced) => {
            words.extend([fenced.waits, fenced.updates].map(u8::from));
            piece_words(&fenced.command, words);
        }
        RenderWork::Release(released) => words.extend(match released {
            Released::Buffer(_) => b"buffer".as_slice(),
            Released::Texture(_) => b"texture",
            Released::Sampler(_) => b"sampler",
            Released::DepthState(_) => b"depth-state",
            Released::Pipeline { .. } => b"pipeline",
        }),
        RenderWork::MakePipelines(new) => words.extend(new.words()),
        RenderWork::ComputeCommands { first, count, .. }
        | RenderWork::ResetCommands { first, count, .. }
        | RenderWork::OptimizeCommands { first, count, .. } => {
            for number in [first, count] {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::ComputeCommandsOfRange { offset, .. } => words.extend(offset.to_le_bytes()),
        RenderWork::EncodeCommand {
            commands: _,
            at,
            command,
        } => {
            words.extend(at.to_le_bytes());
            words.extend(command.words());
        }
        RenderWork::InheritedComputeCommands {
            pipeline: _,
            buffers,
            commands: _,
            first,
            count,
        } => {
            for (_, offset) in buffers {
                words.extend(offset.to_le_bytes());
            }
            for number in [first, count] {
                words.extend(number.to_le_bytes());
            }
        }
        RenderWork::CopyCommands {
            from: _,
            first,
            count,
            into: _,
            into_index,
        } => {
            for number in [first, count, into_index] {
                words.extend(number.to_le_bytes());
            }
        }
    }
}

/// A draw of `count` vertices from 0, one instance.
pub const fn draw(primitive: metal2vulkan::metal::PrimitiveType, count: u32) -> RenderStep {
    RenderStep::Draw {
        primitive,
        first: 0,
        count,
        instances: 1,
    }
}
