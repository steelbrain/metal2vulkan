//! Bindings drawn by lot: what the slots of an encoder hold behind setters of every kind, and what of
//! them a draw or a dispatch leaves to the next.
//!
//! - `bindings-drawn-by-lot`: thirty-two rows, each a fixed chance order of sixteen draws. Before each,
//!   up to four setters touch some slots of one stage or the other: a buffer or a range of them, an
//!   offset alone, bytes the call copies, textures and samplers one at a time or by range, samplers
//!   with levels of the call's own, and now and then a setter of the encoder's again. The rest stands
//!   as the draws before left it. The pipeline changes before every third draw, between functions that
//!   take every slot of their stage and functions that take some; an encoder ends before every sixth
//!   and the next begins with none bound.
//! - `kernel-bindings-drawn-by-lot`: sixteen rows of the same for the dispatches of compute encoders.
//!
//! Each draw reads a word through every slot its two functions take and writes them to a texel of its
//! own: a buffer's words say the buffer and their place in it, a texture's texel which texture, slice
//! and level it is of, and a sample past the texture's edge which address mode and least level the
//! sampler has. The buffers are shared, private and managed; among the textures are views of a slice, a
//! level, another format and another order of channels, and one over a buffer.
//!
//! `commands` draws indirect command buffers by lot in the same way.
//!
//! Beside the device, `lot` works out what each slot holds. Where the two part, the row takes setters,
//! draws and encoders' ends away one at a time while they still do, and shows the fewest a wrong answer
//! needs at `smallest`, which Metal's recording has no place of.
//!
//! # Why this family is safe
//!
//! A draw is one triangle about one texel and a dispatch one thread. No function loops, and each reads
//! fixed places inside what it is given.

mod commands;
mod lot;
#[cfg(test)]
mod tests;

use super::by_lot::{shrunk, Lot};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, LodClamp, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::{Over, TextureRequest, Upload};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::{Element, Value};
use lot::{Kit, Set, Turn, FUNCTIONS, WHOLE_SLOTS};
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, SamplerAddressMode, SamplerBorderColor, SamplerMipFilter,
    TextureSwizzleChannels, TextureType, TextureUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    // The samplers all take coordinates of 0 to 1; the note is of what a stage does with one of texels.
    const NOTES: &[Degradation] = &[Degradation::PixelSamplerScaling];
    vec![
        Scene::new("bindings-drawn-by-lot", draws).announcing(NOTES),
        Scene::new("kernel-bindings-drawn-by-lot", dispatches).announcing(NOTES),
        Scene::new("commands-drawn-by-lot", commands::draws),
        Scene::new("kernel-commands-drawn-by-lot", commands::dispatches),
    ]
}

const FIXTURE: &str = "shader_programs/bindings_by_lot";
const DRAWS: u32 = 16;
/// The planes a draw's words lie in, four to each.
const TARGETS: usize = 4;
/// The bytes a dispatch writes.
const WRITTEN: u32 = 4 * lot::WORDS as u32;

/// The textures' formats: of whole words, of whole codes, and of the sampled ones.
const LONE: PixelFormat = PixelFormat::R32Uint;
const CODES: PixelFormat = PixelFormat::RGBA8Uint;
const SAMPLED: [PixelFormat; 3] = [
    PixelFormat::RGBA8Unorm,
    PixelFormat::BGRA8Unorm,
    PixelFormat::RG8Unorm,
];

/// The objects of a row.
struct Table<'a> {
    kit: &'a Kit,
    /// The pipelines of the kit, in its order.
    pipelines: Vec<Handle>,
    buffers: Vec<Handle>,
    /// The textures of whole numbers, and the sampled ones.
    textures: [Vec<Handle>; 2],
    samplers: Vec<Handle>,
    /// The targets of a row of draws, or the buffer the dispatches write.
    into: Vec<Handle>,
}

/// The bytes of `texels`, four codes each, in `format`.
fn coded(format: PixelFormat, texels: &[[u32; 4]]) -> Vec<u8> {
    let bytes = texels.iter().flat_map(|&[red, green, blue, alpha]| {
        let channels = match format {
            PixelFormat::RG8Unorm => vec![red, green],
            PixelFormat::BGRA8Unorm => vec![blue, green, red, alpha],
            _ => vec![red, green, blue, alpha],
        };
        channels.into_iter().map(|code| code as u8)
    });
    bytes.collect()
}

/// The buffers, by the places [`lot::word`] names: the second is private and the third managed.
fn buffers(b: &mut Bench<'_>) -> Result<Vec<Handle>, Abort> {
    let mut all = Vec::new();
    for at in 0..lot::BUFFERS {
        let words = (0..lot::LENGTH / 4).flat_map(|word| lot::word(at, word).to_le_bytes());
        let words: Vec<u8> = words.collect();
        all.push(match at {
            1 => {
                let (from, private) = (b.buffer(&words)?, b.private(words.len())?);
                b.render(&[RenderWork::CopyBuffer {
                    from,
                    from_offset: 0,
                    into: private,
                    into_offset: 0,
                    length: lot::LENGTH.into(),
                }])?;
                private
            }
            2 => b.managed(&words)?,
            _ => b.buffer(&words)?,
        });
    }
    Ok(all)
}

/// The textures of whole numbers, in the order `lot` reads them.
fn whole(b: &mut Bench<'_>) -> Result<Vec<Handle>, Abort> {
    let viewed = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
    let word = lot::LONE_WORD.to_le_bytes();
    let lone = TextureRequest::read_2d(LONE.as_raw(), 1, 1).used(viewed);
    let lone = b.texture(&lone.loaded(&[Upload::level_0([1; 2], 4, 1, &word)]))?;
    let one = |of: u32| coded(CODES, &[lot::codes(of)]);
    let code = TextureRequest::read_2d(CODES.as_raw(), 1, 1);
    let plain = b.texture(&code.loaded(&[Upload::level_0([1; 2], 4, 1, &one(1))]))?;
    let turned = channels(lot::SWIZZLES[0]);
    let turned = TextureRequest::read_2d(CODES.as_raw(), 1, 1).swizzled(turned);
    let turned = b.texture(&turned.loaded(&[Upload::level_0([1; 2], 4, 1, &one(2))]))?;

    let levels: Vec<[u32; 2]> = (0..lot::SLICES)
        .flat_map(|slice| [0, 1].map(|level| [slice, level]))
        .collect();
    let bytes: Vec<Vec<u8>> = (levels.iter())
        .map(|&at| one(lot::of_slice(at)).repeat(4 >> (2 * at[1])))
        .collect();
    let uploads: Vec<Upload<'_>> = (levels.iter().zip(&bytes))
        .map(|(&[slice, level], bytes)| {
            let side = 2 >> level;
            let mut upload = Upload::level_0([side; 2], 4 * side, side, bytes);
            (upload.slice, upload.level) = (slice, level);
            upload
        })
        .collect();
    let mut sliced = TextureRequest::read_2d(CODES.as_raw(), 2, 2).levels(2);
    (sliced.texture_type, sliced.slices) = (TextureType::Type2DArray, lot::SLICES);
    let sliced = b.texture(&sliced.used(viewed).loaded(&uploads))?;
    let shape = ParentShape::texture_2d(CODES, 2).array(lot::SLICES.into());
    let view = |call, [slice, level]: [u32; 2]| {
        ViewRequest::whole(call, &shape, CODES)
            .slices(TextureType::Type2D, slice.into(), 1)
            .levels(level.into(), 1)
    };
    let slice = b.view(sliced, &view(ViewCall::LevelsSlices, lot::VIEWED[0]))?;
    let turned_slice = view(ViewCall::Swizzled, lot::VIEWED[1]);
    let turned_slice = turned_slice.with_swizzle(channels(lot::SWIZZLES[1]));
    let turned_slice = b.view(sliced, &turned_slice)?;

    let mut words = vec![0; 512];
    words[256..260].copy_from_slice(&lot::LINEAR_WORD.to_le_bytes());
    let mut linear = TextureRequest::read_2d(LONE.as_raw(), 1, 1);
    linear.over = Some(Over::Buffer {
        buffer: b.buffer(&words)?,
        offset: 256,
        bytes_per_row: 256,
    });
    let linear = b.texture(&linear)?;
    let shape = ParentShape::texture_2d(LONE, 1);
    let renamed = ViewRequest::whole(ViewCall::PixelFormat, &shape, CODES);
    let renamed = b.view(lone, &renamed)?;
    Ok(vec![
        lone,
        plain,
        turned,
        slice,
        turned_slice,
        linear,
        renamed,
    ])
}

/// The sampled textures, in the order `lot` samples them.
fn sampled(b: &mut Bench<'_>) -> Result<Vec<Handle>, Abort> {
    let viewed = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
    let mut all = Vec::new();
    for (of, format) in (0u32..).zip(SAMPLED) {
        let bytes = [0, 1].map(|level| {
            let texels: Vec<[u32; 4]> = (0..4 >> level)
                .map(|x| {
                    let [red, green] = lot::sampled([of, level, x]);
                    [red, green, 0, 0xff]
                })
                .collect();
            coded(format, &texels)
        });
        let uploads = [0u32, 1].map(|level| {
            let bytes = &bytes[level as usize];
            let mut upload = Upload::level_0([4 >> level, 1], bytes.len() as u32, 1, bytes);
            upload.level = level;
            upload
        });
        let request = TextureRequest::read_2d(format.as_raw(), 4, 1).levels(2);
        all.push(b.texture(&request.used(viewed).loaded(&uploads))?);
    }
    let shape = |at: usize| ParentShape::texture_2d(SAMPLED[at], 2);
    let level = ViewRequest::whole(ViewCall::LevelsSlices, &shape(0), SAMPLED[0]).levels(1, 1);
    all.push(b.view(all[0], &level)?);
    use metal2vulkan::metal::TextureSwizzle::{Alpha, Blue, Green, Red};
    let turned = ViewRequest::whole(ViewCall::Swizzled, &shape(1), SAMPLED[1]);
    let turned = turned.with_swizzle(channels([Green, Red, Blue, Alpha]));
    all.push(b.view(all[1], &turned)?);
    Ok(all)
}

fn channels(
    [red, green, blue, alpha]: [metal2vulkan::metal::TextureSwizzle; 4],
) -> TextureSwizzleChannels {
    TextureSwizzleChannels::new(red, green, blue, alpha)
}

fn samplers(b: &mut Bench<'_>) -> Result<Vec<Handle>, Abort> {
    let mut all = Vec::new();
    for (mode, least) in lot::SAMPLERS {
        let mut spec = SamplerSpec::new();
        spec.mip_filter = SamplerMipFilter::Nearest;
        (spec.s_address_mode, spec.t_address_mode) = (mode, mode);
        // `ClampToZero` reads the border's colour too: transparent black, the default.
        if mode == SamplerAddressMode::ClampToBorderColor {
            spec.border_color = SamplerBorderColor::OpaqueWhite;
        }
        spec.lod_min_clamp = least as f32;
        all.push(b.sampler(&spec)?);
    }
    Ok(all)
}

/// The clamp of a least level a setter states.
fn clamp(least: u32) -> LodClamp {
    LodClamp {
        min: least as f32,
        max: 8.0,
    }
}

impl<'a> Table<'a> {
    fn new(
        b: &mut Bench<'_>,
        kit: &'a Kit,
        pipelines: Vec<Handle>,
        into: Vec<Handle>,
    ) -> Result<Table<'a>, Abort> {
        Ok(Table {
            kit,
            pipelines,
            buffers: buffers(b)?,
            textures: match kit.has_textures() {
                true => [whole(b)?, sampled(b)?],
                false => Default::default(),
            },
            samplers: match kit.has_textures() {
                true => samplers(b)?,
                false => Vec::new(),
            },
            into,
        })
    }

    /// The textures of the slots from `first` on.
    fn textures(&self, first: usize, textures: &[usize]) -> Vec<Handle> {
        let slots = (first..).zip(textures);
        let handles = slots.map(|(slot, &at)| self.textures[usize::from(slot >= WHOLE_SLOTS)][at]);
        handles.collect()
    }

    fn placed(&self, buffers: &[(usize, u32)]) -> Vec<(Handle, u64)> {
        let placed = buffers.iter();
        let placed = placed.map(|&(at, offset)| (self.buffers[at], offset.into()));
        placed.collect()
    }

    fn samplers(&self, samplers: &[usize]) -> Vec<Handle> {
        samplers.iter().map(|&at| self.samplers[at]).collect()
    }

    /// The call of a render encoder that is `set`.
    fn drawn(&self, set: &Set) -> RenderStep {
        match set {
            Set::Pipeline(at) => RenderStep::Pipeline(self.pipelines[*at]),
            Set::Buffers {
                stage,
                first,
                buffers,
                ranged,
            } => {
                let (index, buffers) = (*first as u32, self.placed(buffers));
                match (stage, ranged, &buffers[..]) {
                    (0, false, &[(buffer, offset)]) => RenderStep::VertexBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    (_, false, &[(buffer, offset)]) => RenderStep::FragmentBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    (0, ..) => RenderStep::VertexBuffers {
                        buffers,
                        first: index,
                    },
                    _ => RenderStep::FragmentBuffers {
                        buffers,
                        first: index,
                    },
                }
            }
            Set::Offset {
                stage,
                slot,
                offset,
            } => {
                let (offset, index) = (u64::from(*offset), *slot as u32);
                match stage {
                    0 => RenderStep::VertexBufferOffset { offset, index },
                    _ => RenderStep::FragmentBufferOffset { offset, index },
                }
            }
            Set::Bytes { stage, slot, tag } => {
                let (bytes, index) = (copied(*tag), *slot as u32);
                match stage {
                    0 => RenderStep::VertexBytes { bytes, index },
                    _ => RenderStep::FragmentBytes { bytes, index },
                }
            }
            Set::Textures {
                stage,
                first,
                textures,
                ranged,
            } => {
                let (index, textures) = (*first as u32, self.textures(*first, textures));
                match (stage, ranged, &textures[..]) {
                    (0, false, &[texture]) => RenderStep::VertexTexture { texture, index },
                    (_, false, &[texture]) => RenderStep::FragmentTexture { texture, index },
                    (0, ..) => RenderStep::VertexTextures {
                        textures,
                        first: index,
                    },
                    _ => RenderStep::FragmentTextures {
                        textures,
                        first: index,
                    },
                }
            }
            Set::Samplers {
                stage,
                first,
                samplers,
                least,
                ranged,
            } => {
                let (first, samplers) = (*first as u32, self.samplers(samplers));
                let Some(least) = least else {
                    return match (stage, ranged, &samplers[..]) {
                        (0, false, &[sampler]) => RenderStep::VertexSampler {
                            sampler,
                            index: first,
                        },
                        (_, false, &[sampler]) => RenderStep::FragmentSampler {
                            sampler,
                            index: first,
                        },
                        (0, ..) => RenderStep::VertexSamplers { samplers, first },
                        _ => RenderStep::FragmentSamplers { samplers, first },
                    };
                };
                let clamps = least.iter().map(|&least| clamp(least));
                let samplers: Vec<_> = samplers.into_iter().zip(clamps).collect();
                match (stage, ranged, &samplers[..]) {
                    (0, false, [(sampler, clamp)]) => RenderStep::VertexSamplerClamped {
                        sampler: *sampler,
                        clamp: *clamp,
                        index: first,
                    },
                    (_, false, [(sampler, clamp)]) => RenderStep::FragmentSamplerClamped {
                        sampler: *sampler,
                        clamp: *clamp,
                        index: first,
                    },
                    (0, ..) => RenderStep::VertexSamplersClamped { samplers, first },
                    _ => RenderStep::FragmentSamplersClamped { samplers, first },
                }
            }
        }
    }

    /// The call of a compute encoder that is `set`.
    fn dispatched(&self, set: &Set) -> ComputeStep {
        match set {
            Set::Pipeline(at) => ComputeStep::Pipeline(self.pipelines[*at]),
            Set::Buffers {
                first,
                buffers,
                ranged,
                ..
            } => {
                let (first, buffers) = (*first as u32, self.placed(buffers));
                match (ranged, &buffers[..]) {
                    (false, &[(buffer, offset)]) => ComputeStep::Buffer {
                        buffer,
                        offset,
                        index: first,
                    },
                    _ => ComputeStep::Buffers { first, buffers },
                }
            }
            Set::Offset { slot, offset, .. } => ComputeStep::BufferOffset {
                offset: u64::from(*offset),
                index: *slot as u32,
            },
            Set::Bytes { slot, tag, .. } => ComputeStep::Bytes {
                bytes: copied(*tag),
                index: *slot as u32,
            },
            Set::Textures {
                first,
                textures,
                ranged,
                ..
            } => {
                let (index, textures) = (*first as u32, self.textures(*first, textures));
                match (ranged, &textures[..]) {
                    (false, &[texture]) => ComputeStep::Texture { texture, index },
                    _ => ComputeStep::Textures {
                        first: index,
                        textures,
                    },
                }
            }
            Set::Samplers {
                first,
                samplers,
                least,
                ranged,
                ..
            } => {
                let (first, samplers) = (*first as u32, self.samplers(samplers));
                let Some(least) = least else {
                    return match (ranged, &samplers[..]) {
                        (false, &[sampler]) => ComputeStep::Sampler {
                            sampler,
                            index: first,
                        },
                        _ => ComputeStep::Samplers { first, samplers },
                    };
                };
                let clamps = least.iter().map(|&least| clamp(least));
                let clamped = samplers.into_iter().zip(clamps);
                let samplers: Vec<_> = clamped.map(|(at, by)| (at, by.min, by.max)).collect();
                match (ranged, &samplers[..]) {
                    (false, &[(sampler, lod_min, lod_max)]) => ComputeStep::ClampedSampler {
                        sampler,
                        lod_min,
                        lod_max,
                        index: first,
                    },
                    _ => ComputeStep::ClampedSamplers { first, samplers },
                }
            }
        }
    }

    /// The words the draws or dispatches of `turns` write, each at its place in the row.
    fn words(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<(u32, Vec<u32>)>, Abort> {
        let planes = match self.into.len() {
            1 => vec![self.dispatch(b, turns)?],
            _ => self.draw(b, turns)?,
        };
        let drawn = turns.iter().filter(|turn| turn.drawn.is_some());
        let words = drawn.map(|turn| {
            let words = planes.iter().flat_map(|plane| {
                let width = plane.len() / DRAWS as usize;
                let place = turn.at as usize * width;
                let words = plane[place..place + width].as_chunks::<4>().0.iter();
                words.map(|word| u32::from_le_bytes(*word))
            });
            (turn.at, words.collect())
        });
        Ok(words.collect())
    }

    fn draw(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<Vec<u8>>, Abort> {
        let passes = encoders(turns).enumerate().map(|(at, turns)| {
            let mut steps = Vec::new();
            for turn in turns {
                steps.extend(turn.sets.iter().map(|set| self.drawn(set)));
                if turn.drawn.is_some() {
                    steps.push(RenderStep::Draw {
                        primitive: PrimitiveType::Triangle,
                        first: 3 * turn.at,
                        count: 3,
                        instances: 1,
                    });
                }
            }
            let colors = self.into.iter().map(|&target| match at {
                0 => PassColor::cleared(target, [0.0; 4]),
                _ => PassColor::loaded(target),
            });
            RenderWork::Pass(RenderPass::clearing(colors.collect()).drawing(steps))
        });
        b.render(&passes.collect::<Vec<_>>())?;
        let planes = self.into.iter();
        let planes = planes.map(|&target| b.texels(target, [DRAWS, 1], Element::U32, 4));
        planes.collect()
    }

    fn dispatch(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<u8>, Abort> {
        b.render(&[RenderWork::FillBuffer {
            buffer: self.into[0],
            offset: 0,
            length: (DRAWS * WRITTEN).into(),
            value: 0,
        }])?;
        for turns in encoders(turns) {
            let mut steps = Vec::new();
            for turn in turns {
                steps.extend(turn.sets.iter().map(|set| self.dispatched(set)));
                if turn.drawn.is_some() {
                    steps.push(ComputeStep::Buffer {
                        buffer: self.into[0],
                        offset: u64::from(turn.at * WRITTEN),
                        index: 8,
                    });
                    steps.push(ComputeStep::DispatchThreads {
                        grid: [1; 3],
                        threads: [1; 3],
                    });
                }
            }
            b.compute(&steps)?;
        }
        b.read(self.into[0], (DRAWS * WRITTEN) as usize)
    }

    /// The row's sixteen draws, with what a wrong answer needs.
    fn shows(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<(), Abort> {
        let right = |turns: &[Turn]| lot::answers(self.kit, turns);
        let words = self.words(b, turns)?;
        for (at, words) in &words {
            let stages = words.chunks(lot::WORDS);
            let lines = stages.map(|words| {
                let words: Vec<_> = words.iter().map(|word| format!("{word:08x}")).collect();
                words.join(" ")
            });
            b.shows_value(&format!("draw-{at}"), Value::Lines(lines.collect()));
        }
        if let Some(parted) = b.parted(&words, || right(turns)) {
            let sound = |turns: &[Turn]| right(turns).is_some_and(|all| !all.is_empty());
            let smallest = shrunk(parted, turns.to_vec(), sound, |fewer| {
                Ok(Some(self.words(b, fewer)?) != right(fewer))
            })?;
            let mut lines = Vec::new();
            for turn in &smallest {
                if turn.begins {
                    lines.push("an encoder".to_owned());
                }
                lines.extend(turn.sets.iter().map(|set| self.kit.word(set)));
                if turn.drawn.is_some() {
                    lines.push(format!("draw {}", turn.at));
                }
            }
            lines.push(format!("{:x?}", self.words(b, &smallest)?));
            lines.push(format!("for {:x?}", right(&smallest)));
            b.shows_value("smallest", Value::Lines(lines));
        }
        Ok(())
    }
}

/// The bytes a setter copies for `tag`.
fn copied(tag: u32) -> Vec<u8> {
    let words = (0..lot::COPIED / 4).flat_map(|at| lot::copied(tag, at).to_le_bytes());
    words.collect()
}

/// The turns of each encoder.
fn encoders(turns: &[Turn]) -> impl Iterator<Item = &[Turn]> {
    turns.chunk_by(|_, next| !next.begins)
}

fn draws(b: &mut Bench<'_>) {
    for row in 0..32 {
        b.lone_row(&format!("draws-{row}"), |b| {
            let mut lot = Lot::of_row(row);
            let kit = Kit::new(&mut lot, &FUNCTIONS, 2);
            let turns = lot::turns(&mut lot, &kit);
            let mut pipelines = Vec::new();
            for functions in &kit.pipelines {
                let names = [("placed", functions[0]), ("read", functions[1])];
                let [vertex, fragment] =
                    names.map(|(stage, at)| format!("{stage}_{}", FUNCTIONS[at].name));
                let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint)); TARGETS];
                let spec = RenderPipelineSpec::new(&vertex, &fragment, &colors);
                pipelines.push(b.pipeline(FIXTURE, &spec)?);
            }
            let mut targets = Vec::new();
            for _ in 0..TARGETS {
                let spec = TargetSpec::plain(PixelFormat::RGBA32Uint, [DRAWS, 1]);
                targets.push(b.target(&spec)?);
            }
            Table::new(b, &kit, pipelines, targets)?.shows(b, &turns)
        });
    }
}

fn dispatches(b: &mut Bench<'_>) {
    for row in 0..16 {
        b.lone_row(&format!("dispatches-{row}"), |b| {
            let mut lot = Lot::of_row(64 + row);
            let kit = Kit::new(&mut lot, &FUNCTIONS, 1);
            let turns = lot::turns(&mut lot, &kit);
            let mut kernels = Vec::new();
            for functions in &kit.pipelines {
                let name = format!("store_{}", FUNCTIONS[functions[0]].name);
                kernels.push(b.kernel(FIXTURE, &name)?);
            }
            let into = b.zeroed((DRAWS * WRITTEN) as usize)?;
            Table::new(b, &kit, kernels, vec![into])?.shows(b, &turns)
        });
    }
}
