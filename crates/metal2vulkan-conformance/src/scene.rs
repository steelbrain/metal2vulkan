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
use crate::case::{
    Abort, Answer, Case, Handle, Input, MeshFunctions, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor};
use crate::recording::ShaderRef;
use crate::render::{
    Dispatch, Plane, ReadAt, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::texture::TextureRequest;
use crate::texture_views::ViewRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use std::collections::BTreeMap;

/// A render case stated as one function.
pub struct Scene {
    pub name: &'static str,
    /// The scene's rows. It branches on nothing a side answers.
    pub build: fn(&mut Bench<'_>),
    /// The static notes the scene's work announces on the runtime, past the suite's native ones.
    pub notices: &'static [Degradation],
}

impl Scene {
    /// The scene `name` of `build`, whose work announces no note of its own.
    pub const fn new(name: &'static str, build: fn(&mut Bench<'_>)) -> Self {
        Self {
            name,
            build,
            notices: &[],
        }
    }

    /// The scene whose work announces `notices`.
    #[must_use]
    pub const fn announcing(mut self, notices: &'static [Degradation]) -> Self {
        self.notices = notices;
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
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(self.stated()?.inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        (self.notices.iter())
            .map(|kind| crate::replay::notice_allowance(kind.code()))
            .collect()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        (self.build)(&mut Bench {
            on: On::Side {
                side,
                sites,
                held: Vec::new(),
            },
            libraries: BTreeMap::new(),
            row: String::new(),
            made: 0,
        });
        Ok(())
    }
}

/// What a scene feeds its run.
#[derive(Default)]
struct Stated {
    inputs: Vec<Input>,
    /// The functions each fixture's pipelines name, in the order the scene names them.
    entries: BTreeMap<&'static str, Vec<String>>,
    failed: Option<String>,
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

    /// Note that a pipeline runs `entries` of `fixture`.
    fn runs(&mut self, fixture: &'static str, entries: String) {
        if let On::Paper(stated) = &mut self.on {
            let held = stated.entries.entry(fixture).or_default();
            if !held.contains(&entries) {
                held.push(entries);
            }
        }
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
            let of = stage.library.unwrap_or(library);
            let named =
                (self.libraries.iter()).find_map(|(name, held)| (*held == of).then_some(*name));
            self.runs(named.unwrap_or(fixture), stage.entry.to_owned());
        }
        self.make("render-pipeline", &spec.words(), Handle(0), |side| {
            side.render_pipeline(library, spec)
        })
    }

    /// The mesh render pipeline of `fixture`'s `functions`.
    pub fn mesh_pipeline(
        &mut self,
        fixture: &'static str,
        functions: &MeshFunctions<'_>,
    ) -> Result<Handle, Abort> {
        let library = self.library(fixture)?;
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
        self.make("mesh-pipeline", &words, Handle(0), |side| {
            side.mesh_pipeline(library, functions)
        })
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

    /// One command buffer of `work`, committed and waited for: a piece the side refused ends the
    /// row, and so does a status other than `Completed`.
    pub fn render(&mut self, work: &[RenderWork]) -> Result<(), Abort> {
        let (status, error) = self.ending(work)?;
        if matches!(self.on, On::Paper(_)) || status == Value::unit_variant("Completed") {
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
        RenderWork::ComputeCommands { first, count, .. }
        | RenderWork::ResetCommands { first, count, .. }
        | RenderWork::OptimizeCommands { first, count, .. } => {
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
