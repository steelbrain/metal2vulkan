//! A workload as data: what the [`Harness`](crate::run::Harness) makes, the calls of one run, and
//! what the first run must leave in the buffers and textures.

use crate::{Result, Size, Storage};
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
use metal2vulkan::metal::{DataType, PixelFormat, TextureType, TextureUsage};
use std::ops::Range;

/// One workload.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Its name in reports.
    pub name: String,
    /// The library its kernels are in.
    pub library: Source,
    /// The buffers it makes, in order; dispatches and expectations name them by index.
    pub buffers: Vec<BufferPlan>,
    /// The textures it makes, in order; dispatches and expectations name them by index.
    pub textures: Vec<TexturePlan>,
    /// The dispatches of one run, in order, cut into command buffers ([`per_command_buffer`]) and
    /// those into compute encoders ([`per_encoder`]).
    ///
    /// [`per_command_buffer`]: Self::per_command_buffer
    /// [`per_encoder`]: Self::per_encoder
    pub dispatches: Vec<Dispatch>,
    /// How many dispatches each command buffer of a run holds, its command buffers committed in
    /// order; `None`: one command buffer holds them all.
    pub per_command_buffer: Option<usize>,
    /// How many dispatches each compute encoder of a command buffer holds, its encoders ended in
    /// order; `None`: one encoder holds the command buffer's. A binding stays set for the
    /// dispatches after it in its encoder, not in the next.
    pub per_encoder: Option<usize>,
    /// Whether each command buffer of its timed runs takes a completed handler
    /// (`addCompletedHandler:`) that times it from just before its `commit` until the handler
    /// runs: its commit-to-complete time ([`Report::commit_us`]). The others take no handler.
    ///
    /// [`Report::commit_us`]: crate::run::Report::commit_us
    pub commit_to_complete: bool,
    /// Whether its runs are a program's frames, timed as a program sees them (with
    /// [`commit_to_complete`](Self::commit_to_complete)): their throughput, two runs in flight,
    /// from one run's last completed handler to the next's ([`Report::throughput_us`]), is its
    /// matrix time ([`run::matrix_time`]), and their latency from idle, one run in flight, from
    /// its first `commit` to its last completed handler ([`Report::from_idle_us`]), is a row of
    /// its own.
    ///
    /// [`Report::throughput_us`]: crate::run::Report::throughput_us
    /// [`Report::from_idle_us`]: crate::run::Report::from_idle_us
    /// [`run::matrix_time`]: crate::run::matrix_time
    pub frames: bool,
    /// Where set, the device decides the plan's size: this plan is the workload at its base size,
    /// which the harness times first, then runs at the size [`Scaled`] chooses from that time
    /// ([`run::run_sized`]).
    ///
    /// [`run::run_sized`]: crate::run::run_sized
    pub scaled: Option<Scaled>,
    /// What the first run must leave in its buffers: a CPU reference.
    pub expect: Vec<Expect>,
    /// What the first run must leave in its textures: a CPU reference.
    pub expect_textures: Vec<TextureExpect>,
}

/// A workload whose size follows the device: `build(size)` is the workload at `size` (a count of
/// rounds, or anything its time grows in proportion to). Timed at `base`, it runs at `base`
/// times the power of two, at most [`Scaled::MOST_DOUBLINGS`] doublings, that brings one command
/// buffer's GPU time nearest `target_us` by ratio: a rule of the time it measured alone, the same
/// on every device.
#[derive(Clone, Copy, Debug)]
pub struct Scaled {
    /// The workload at a size.
    pub build: fn(u32) -> Plan,
    /// The size timed first.
    pub base: u32,
    /// The GPU time of one command buffer to size it to, in microseconds.
    pub target_us: f64,
}

impl Scaled {
    /// The most doublings of `base` [`Scaled::size`] takes.
    pub const MOST_DOUBLINGS: u32 = 10;

    /// The size for a command buffer that took `base_us` of GPU time at `base`: `base` times
    /// 2^k, k the nearest whole number to log2(`target_us` / `base_us`) within 0 and
    /// [`Scaled::MOST_DOUBLINGS`]; `base` where no time was measured (`base_us` not above 0).
    pub fn size(&self, base_us: f64) -> u32 {
        if base_us.is_nan() || base_us <= 0.0 {
            return self.base;
        }
        let doublings = (self.target_us / base_us).log2().round();
        self.base << (doublings.clamp(0.0, f64::from(Self::MOST_DOUBLINGS)) as u32)
    }
}

/// Where a plan's kernels are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The authored workloads' library (`crate::authored`).
    Authored,
    /// The render library (`crate::authored::render_library_air`): `colored_vertex` and
    /// `colored_fragment`.
    Render,
}

/// One buffer of a plan.
#[derive(Clone, Debug)]
pub struct BufferPlan {
    /// Its length in bytes: a multiple of 16, the harness's transfer unit.
    pub length: u64,
    /// Its storage mode.
    pub storage: Storage,
    /// The bytes it starts with, `length` of them: for `Shared` storage written through
    /// `contents`, for `Private` copied in from a `Shared` buffer by the harness's own kernel.
    /// `None`: as `newBufferWithLength:` made it.
    pub contents: Option<Vec<u8>>,
    /// The range the CPU writes again before each run, with the buffer's starting bytes there
    /// (zero where it has none), and marks with `didModifyRange:` where `Managed`: a program's
    /// update of a buffer before each frame. A `Shared` or `Managed` buffer's alone.
    pub modified: Option<Range<u64>>,
}

impl BufferPlan {
    /// What is wrong with its modified range, if anything.
    pub fn modify_problem(&self) -> Option<String> {
        let range = self.modified.as_ref()?;
        if self.storage == Storage::Private {
            return Some("the CPU writes no private buffer".to_owned());
        }
        if range.is_empty() || range.end > self.length {
            return Some(format!(
                "its modified range {range:?} is not within its {} bytes",
                self.length
            ));
        }
        None
    }
}

/// One texture of a plan: its `MTLTextureDescriptor` (one level, the default swizzle and CPU
/// cache mode), what makes it, and what it starts with.
#[derive(Clone, Debug)]
pub struct TexturePlan {
    /// `textureType`: 2D, 2D multisample, or a texture buffer.
    pub texture_type: TextureType,
    /// `pixelFormat`: one of those whose element size the harness knows ([`element_bytes`]).
    pub pixel_format: PixelFormat,
    /// Its width in texels.
    pub width: u32,
    /// Its height in texels.
    pub height: u32,
    /// `sampleCount`: 1, or more for a `Type2DMultisample` texture, which only a draw renders
    /// into and only its pass's resolve reads ([`Grid::Draw`]).
    pub sample_count: u32,
    /// `usage`.
    pub usage: TextureUsage,
    /// `storageMode`.
    pub storage: Storage,
    /// What makes it.
    pub source: TextureSource,
    /// The texels it starts with, row by row, four `float`s each, written in by the harness's own
    /// kernel (`texels_in`) from a `Shared` buffer: a texture of the authored shape alone
    /// ([`TexturePlan::rgba16_float`]). `None`: it is as made, and Metal leaves a new texture's
    /// contents undefined.
    pub texels: Option<Vec<f32>>,
}

impl TexturePlan {
    /// The authored workloads' texture: 2D, `RGBA16Float`, `Private`, of `ShaderRead |
    /// ShaderWrite` usage, made by the device, starting with `texels` where given. Its width and
    /// height are multiples of 16, the harness's texel kernels' threadgroups.
    pub fn rgba16_float(width: u32, height: u32, texels: Option<Vec<f32>>) -> TexturePlan {
        TexturePlan {
            texture_type: TextureType::Type2D,
            pixel_format: PixelFormat::RGBA16Float,
            width,
            height,
            sample_count: 1,
            usage: TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            storage: Storage::Private,
            source: TextureSource::Plain,
            texels,
        }
    }

    /// The bytes of one row of its texels, rows tightly packed; `None` for a format whose element
    /// size the harness does not know.
    pub fn row_bytes(&self) -> Option<u64> {
        element_bytes(self.pixel_format).map(|element| u64::from(element) * u64::from(self.width))
    }

    /// What is wrong with it, if anything; `texels_move` where the harness's texel kernels move
    /// its texels in or out (its `texels`, or an expectation of the plan's).
    pub fn problem(&self, texels_move: bool) -> Option<String> {
        let (width, height) = (self.width, self.height);
        if width == 0 || height == 0 {
            return Some(format!("its size {width}x{height} is empty"));
        }
        let over_buffer = matches!(self.source, TextureSource::Buffer { .. });
        if over_buffer || self.texture_type == TextureType::TextureBuffer {
            let moved = texels_move || self.texels.is_some();
            let one_row = (height, self.sample_count) == (1, 1);
            if !(over_buffer && self.texture_type == TextureType::TextureBuffer && one_row)
                || moved
                || self.row_bytes().is_none()
            {
                return Some(
                    "a texture buffer is a view of a plan buffer's bytes of a format whose \
                     element size the harness knows, one row of one sample, whose texels the \
                     buffer's contents hold"
                        .to_owned(),
                );
            }
            return None;
        }
        match (self.texture_type, self.sample_count) {
            (TextureType::Type2D, 1) => {}
            (TextureType::Type2DMultisample, 2..) => {
                if texels_move || self.texels.is_some() {
                    return Some(
                        "a multisample texture's texels are a draw's alone: no kernel moves them"
                            .to_owned(),
                    );
                }
                return None;
            }
            (kind, samples) => {
                return Some(format!(
                    "a {kind:?} texture of {samples} samples: the harness makes 2D textures of \
                     one sample, and 2D multisample textures of more"
                ))
            }
        }
        if !(texels_move || self.texels.is_some()) {
            return None;
        }
        if width % 16 != 0 || height % 16 != 0 {
            return Some(format!(
                "its size {width}x{height} is not in whole 16x16 tiles"
            ));
        }
        let authored = TexturePlan::rgba16_float(width, height, None);
        if self.pixel_format != authored.pixel_format || !self.usage.contains(authored.usage) {
            return Some(
                "its texels move through the harness's texel kernels, which take a 2D \
                 RGBA16Float texture of ShaderRead and ShaderWrite usage"
                    .to_owned(),
            );
        }
        match &self.texels {
            Some(texels) if texels.len() as u64 != 4 * u64::from(width) * u64::from(height) => {
                Some(format!(
                    "it has {} floats of texels for {width}x{height}",
                    texels.len()
                ))
            }
            _ => None,
        }
    }
}

/// What makes a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureSource {
    /// `newTextureWithDescriptor:` of the device.
    Plain,
    /// `newTextureWithDescriptor:offset:bytesPerRow:` of the plan's buffer `buffer`, by index, at
    /// offset 0, its row its width's bytes: a texture buffer (`MTLTextureTypeTextureBuffer`), a
    /// view of the buffer's bytes, of the buffer's storage.
    Buffer {
        /// The buffer, by index.
        buffer: usize,
    },
}

/// The bytes of one element of `pixel_format`, Metal's sizes, for the formats the workloads'
/// texture buffers are of.
pub fn element_bytes(pixel_format: PixelFormat) -> Option<u32> {
    use PixelFormat as F;
    Some(match pixel_format {
        F::R8Unorm => 1,
        F::R16Unorm | F::B5G6R5Unorm => 2,
        F::BGRA8Unorm => 4,
        F::RGBA16Unorm => 8,
        _ => return None,
    })
}

/// One dispatch: the calls an encoder makes for it. The pipeline state is set where it differs
/// from the dispatch before's; bindings stay set for the dispatches after, as Metal's do.
#[derive(Clone, Debug)]
pub struct Dispatch {
    /// The kernel's name in the plan's library.
    pub function: String,
    /// The values of the kernel's function constants, by index; none where it declares none.
    pub constants: Vec<Constant>,
    /// The binding calls before the dispatch, in order.
    pub bindings: Vec<Binding>,
    /// The dispatch call.
    pub grid: Grid,
}

/// A function constant's value, as `setConstantValue:type:atIndex:` takes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constant {
    /// The constant's index.
    pub index: u32,
    /// Its `MTLDataType`, raw.
    pub data_type: u32,
    /// Its bytes.
    pub value: Vec<u8>,
}

/// `constants` as the translator's `MTLFunctionConstantValues`, which the runtime takes.
pub(crate) fn values(constants: &[Constant]) -> Result<FunctionConstantValues> {
    let mut values = FunctionConstantValues::defaults();
    for constant in constants {
        let data_type = DataType::try_from(constant.data_type)?;
        let value = FunctionConstantValue::new(data_type, constant.value.as_slice());
        values = values.with_index(constant.index, value);
    }
    Ok(values)
}

/// A binding call.
#[derive(Clone, Debug)]
pub enum Binding {
    /// `setBuffer:offset:atIndex:` of the plan's buffer `buffer`.
    Buffer {
        /// The argument table index.
        index: u32,
        /// The plan's buffer.
        buffer: usize,
        /// The offset in it.
        offset: u64,
    },
    /// `setBytes:length:atIndex:`.
    Bytes {
        /// The argument table index.
        index: u32,
        /// The bytes.
        bytes: Vec<u8>,
    },
    /// `setTexture:atIndex:` of the plan's texture `texture`.
    Texture {
        /// The texture table index.
        index: u32,
        /// The plan's texture.
        texture: usize,
    },
    /// An argument buffer that holds the resource ID of the plan's texture `texture` alone, bound
    /// at `index`, and what makes the texture resident: `useHeap:` of the heap the plan's buffer
    /// `heap` lies in, the texture's bytes, or `useResource:usage:` of the texture, read, where it
    /// is none.
    TextureHandle {
        /// The buffer table index of the argument buffer.
        index: u32,
        /// The plan's texture.
        texture: usize,
        /// The plan's buffer whose heap is declared.
        heap: Option<usize>,
    },
    /// `setSamplerState:atIndex:` of the workloads' one sampler state: linear filtering, the rest
    /// Metal's defaults (normalized coordinates, each clamped to the edge).
    Sampler {
        /// The sampler table index.
        index: u32,
    },
}

/// A dispatch call, or a draw.
#[derive(Clone, Copy, Debug)]
pub enum Grid {
    /// `dispatchThreadgroups:threadsPerThreadgroup:`.
    Threadgroups {
        /// Threadgroups per grid.
        groups: Size,
        /// Threads per threadgroup.
        threads: Size,
    },
    /// `dispatchThreads:threadsPerThreadgroup:`.
    Threads {
        /// Threads per grid.
        threads: Size,
        /// Threads per threadgroup.
        per_group: Size,
    },
    /// `drawPrimitives:vertexStart:vertexCount:` of triangles from vertex 0, in a render encoder
    /// whose one colour attachment is the plan's texture `target`, cleared to zero as the pass
    /// starts, and stored as it ends, or resolved into the plan's texture `resolve` where given
    /// (`MTLStoreActionMultisampleResolve`): consecutive draws into one target share one pass. The
    /// step's function is the vertex function, its render pipeline state `fragment`'s too, drawing
    /// into `target`'s format and sample count with Metal's defaults otherwise; its bindings are
    /// the vertex function's buffers
    /// (`setVertexBuffer:offset:atIndex:`) and the fragment function's textures
    /// (`setFragmentTexture:atIndex:`), and a draw binds nothing else.
    Draw {
        /// The fragment function's name in the plan's library.
        fragment: &'static str,
        /// The plan's texture it draws into, of `RenderTarget` usage.
        target: usize,
        /// The plan's texture the pass resolves `target` into: of `RenderTarget` usage, one
        /// sample, and `target`'s format and size, where `target` has more than one sample.
        resolve: Option<usize>,
        /// Its vertices.
        vertex_count: u32,
    },
}

impl Grid {
    /// Threadgroups of 256 threads in one dimension.
    pub fn groups_of_256(groups: u64) -> Grid {
        Grid::Threadgroups {
            groups: [groups, 1, 1],
            threads: [256, 1, 1],
        }
    }
}

/// What a buffer must hold after the first run.
#[derive(Clone, Debug)]
pub struct Expect {
    /// The plan's buffer.
    pub buffer: usize,
    /// Its contents from its start.
    pub values: Values,
}

/// What a texture must hold after the first run.
#[derive(Clone, Debug)]
pub struct TextureExpect {
    /// The plan's texture.
    pub texture: usize,
    /// Its texels from its first, row by row, four `float`s each, as the harness's own kernel
    /// reads them out (`texels_out`).
    pub values: Values,
}

/// Expected contents.
#[derive(Clone, Debug)]
pub enum Values {
    /// 32-bit words, each exactly.
    Words(Vec<u32>),
    /// `float`s, each within `tolerance` of its value, a NaN matching a NaN: the device's own
    /// arithmetic may differ from the CPU's in its last bits.
    Floats {
        /// The values.
        values: Vec<f32>,
        /// The largest difference allowed.
        tolerance: f32,
    },
}

impl Values {
    /// The bytes the values cover.
    pub fn length(&self) -> u64 {
        let count = match self {
            Values::Words(words) => words.len(),
            Values::Floats { values, .. } => values.len(),
        };
        4 * count as u64
    }

    /// `Ok` where `bytes` (little-endian) holds the values; else how many differ and the first.
    pub fn compare(&self, bytes: &[u8]) -> Result<()> {
        let words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w));
        let (mut differ, mut first) = (0usize, None);
        let mut note = |index: usize, got: String, want: String| {
            differ += 1;
            first.get_or_insert((index, got, want));
        };
        match self {
            Values::Words(want) => {
                for (index, (got, &want)) in words.zip(want).enumerate() {
                    if got != want {
                        note(index, format!("{got:#x}"), format!("{want:#x}"));
                    }
                }
            }
            Values::Floats { values, tolerance } => {
                for (index, (got, &want)) in words.map(f32::from_bits).zip(values).enumerate() {
                    // The difference is false for a NaN on either side.
                    let within =
                        (got - want).abs() <= *tolerance || (got.is_nan() && want.is_nan());
                    if !within {
                        note(index, format!("{got}"), format!("{want} +- {tolerance}"));
                    }
                }
            }
        }
        match first {
            None => Ok(()),
            Some((index, got, want)) => Err(format!(
                "{differ} values differ; the first, [{index}], is {got}, not {want}"
            )
            .into()),
        }
    }
}

impl Plan {
    /// The command buffers of one run.
    pub fn command_buffers(&self) -> usize {
        (self.per_command_buffer).map_or(1, |per| self.dispatches.len().div_ceil(per))
    }

    /// Whether the harness's texel kernels move texels of the plan's: into a texture that starts
    /// with texels, or out of one the plan expects texels in.
    pub(crate) fn moves_texels(&self) -> bool {
        !self.expect_textures.is_empty() || self.textures.iter().any(|t| t.texels.is_some())
    }

    /// `Ok` where every index it names exists and every length is whole and agrees, and where
    /// its runs are frames only with their commit-to-complete times timed.
    pub fn validate(&self) -> Result<()> {
        let name = &self.name;
        if self.frames && !self.commit_to_complete {
            return Err(format!("{name}: its runs are frames, timed by their completed handlers, but its command buffers take none").into());
        }
        for (i, buffer) in self.buffers.iter().enumerate() {
            if buffer.length == 0 || buffer.length % 16 != 0 {
                return Err(format!(
                    "{name}: buffer {i}'s length {} is not a positive multiple of 16",
                    buffer.length
                )
                .into());
            }
            if let Some(problem) = buffer.modify_problem() {
                return Err(format!("{name}: buffer {i}: {problem}").into());
            }
            if let Some(contents) = &buffer.contents {
                if contents.len() as u64 != buffer.length {
                    return Err(format!(
                        "{name}: buffer {i} has {} bytes of contents for {}",
                        contents.len(),
                        buffer.length
                    )
                    .into());
                }
            }
        }
        for (i, texture) in self.textures.iter().enumerate() {
            let expected = self
                .expect_textures
                .iter()
                .any(|expect| expect.texture == i);
            if let Some(problem) = texture.problem(expected) {
                return Err(format!("{name}: texture {i}: {problem}").into());
            }
            if let TextureSource::Buffer { buffer } = texture.source {
                let fits = (self.buffers.get(buffer).zip(texture.row_bytes()))
                    .is_some_and(|(b, row)| row <= b.length);
                if !fits {
                    return Err(format!(
                        "{name}: texture {i} views buffer {buffer}, which the plan lacks or \
                         which is shorter than its texels"
                    )
                    .into());
                }
            }
        }
        let known = |buffer: usize| buffer < self.buffers.len();
        for (i, dispatch) in self.dispatches.iter().enumerate() {
            if let Grid::Draw {
                target, resolve, ..
            } = dispatch.grid
            {
                let renders = |t: &TexturePlan| t.usage.contains(TextureUsage::RENDER_TARGET);
                let Some(samples) = self.textures.get(target).filter(|t| renders(t)) else {
                    return Err(format!(
                        "{name}: dispatch {i} draws into texture {target}, which the plan lacks \
                         or made without RenderTarget usage"
                    )
                    .into());
                };
                if let Some(into) = resolve {
                    let fits = (self.textures.get(into)).is_some_and(|t| {
                        renders(t)
                            && t.sample_count == 1
                            && samples.sample_count > 1
                            && (t.pixel_format, t.width, t.height)
                                == (samples.pixel_format, samples.width, samples.height)
                    });
                    if !fits {
                        return Err(format!(
                            "{name}: dispatch {i} resolves texture {target} into texture {into}, \
                             which the plan lacks, or which is not a 1-sample RenderTarget \
                             texture of a multisample target's format and size"
                        )
                        .into());
                    }
                }
                let drawn = (dispatch.bindings.iter()).all(|binding| {
                    matches!(binding, Binding::Buffer { .. } | Binding::Texture { .. })
                });
                if !drawn {
                    return Err(format!(
                        "{name}: dispatch {i} is a draw, which binds vertex buffers and fragment \
                         textures alone"
                    )
                    .into());
                }
            }
            for binding in &dispatch.bindings {
                let (kind, at, count) = match binding {
                    Binding::Buffer { buffer, .. } => ("buffer", *buffer, self.buffers.len()),
                    Binding::TextureHandle {
                        heap: Some(buffer), ..
                    } if *buffer >= self.buffers.len() => ("buffer", *buffer, self.buffers.len()),
                    Binding::Texture { texture, .. } | Binding::TextureHandle { texture, .. } => {
                        ("texture", *texture, self.textures.len())
                    }
                    Binding::Bytes { .. } | Binding::Sampler { .. } => continue,
                };
                if at >= count {
                    return Err(format!(
                        "{name}: dispatch {i} binds {kind} {at}, which the plan lacks"
                    )
                    .into());
                }
            }
        }
        for expect in &self.expect {
            if !known(expect.buffer) {
                return Err(format!(
                    "{name}: an expectation names buffer {}, which the plan lacks",
                    expect.buffer
                )
                .into());
            }
            if expect.values.length() > self.buffers[expect.buffer].length {
                return Err(format!(
                    "{name}: buffer {} is shorter than its expected values",
                    expect.buffer
                )
                .into());
            }
        }
        for expect in &self.expect_textures {
            let Some(texture) = self.textures.get(expect.texture) else {
                return Err(format!(
                    "{name}: an expectation names texture {}, which the plan lacks",
                    expect.texture
                )
                .into());
            };
            if expect.values.length() > 16 * u64::from(texture.width) * u64::from(texture.height) {
                return Err(format!(
                    "{name}: texture {} is smaller than its expected values",
                    expect.texture
                )
                .into());
            }
        }
        if self.dispatches.is_empty()
            || self.per_command_buffer == Some(0)
            || self.per_encoder == Some(0)
        {
            return Err(format!("{name}: its command buffers or encoders hold no dispatch").into());
        }
        Ok(())
    }
}

/// `count` words of SplitMix64 from `seed`, the low half of each output: the harness's inputs.
pub fn seeded_words(seed: u64, count: usize) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u32
        })
        .collect()
}
