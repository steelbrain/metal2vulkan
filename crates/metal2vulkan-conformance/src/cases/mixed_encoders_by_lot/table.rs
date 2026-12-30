//! A row's objects, and its commands encoded and read back.

use super::blocks::along;
use super::deep::{formats, Deep, FAR};
use super::held::{first_words, host_words};
use super::places::{Fences, Placed};
use super::queues::{Orders, Unit};
use super::things::Things;
use super::*;
use crate::render::HeapPlace;
use metal2vulkan::metal::{RenderStages, ResourceUsage};
use std::mem::discriminant;

/// What a render pipeline is made by.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Drawn {
    source: u32,
    /// Whether it writes a buffer.
    keeps: bool,
    /// The targets there are.
    targets: [bool; 3],
    blend: usize,
    masked: bool,
    /// The texture of its depth attachment, where it has one.
    deep: Option<usize>,
    /// The kind of what its vertex function reads for its fragments, or 0.
    told: u32,
}

/// What a pipeline whose vertex function stores is made by: what it reads and writes, and the
/// attachments of its pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Storing {
    kinds: [u32; 2],
    targets: [bool; 3],
    deep: Option<usize>,
}

/// A row's objects.
pub(super) struct Table {
    pub(super) kinds: Kinds,
    pub(super) row: u32,
    /// Whether each command buffer is committed as soon as it is encoded, or all behind the last.
    pub(super) at_once: bool,
    pub(super) textures: Vec<Handle>,
    /// The view of each image alone, in the order of [`images`].
    pub(super) views: Vec<Handle>,
    pub(super) buffers: Vec<Handle>,
    pub(super) draws: Vec<(Drawn, Handle)>,
    pub(super) kernels: Vec<([u32; 2], Handle)>,
    pub(super) storing: Vec<(Storing, Handle)>,
    /// The fences that order the places of a heap.
    fences: Fences,
    /// The depth and stencil states.
    pub(super) states: Vec<(DepthStencilDescriptor, Handle)>,
    /// The tables in memory its steps find what they read and write in, where they do.
    pub(super) things: Things,
}

/// The function constants of `source`, `target` and `keeps`.
pub(super) fn constants(source: u32, target: u32, keeps: bool) -> [ConstantValue; 3] {
    let number = |index, value: u32| ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    };
    [
        number(0, source),
        number(1, target),
        ConstantValue::bool_at(2, keeps),
    ]
}

/// The view of `image` alone.
fn one_image(image: Image) -> ViewRequest {
    ViewRequest {
        call: ViewCall::LevelsSlices,
        format: match image.texture {
            DEPTH => PixelFormat::Depth32Float,
            BOTH => PixelFormat::Depth32FloatStencil8,
            STENCIL => PixelFormat::X32Stencil8,
            texture @ PACKED.. => PACKS[texture - PACKED],
            _ => FORMATS[image.format()],
        },
        texture_type: TextureType::Type2D,
        first_level: image.level.into(),
        level_count: 1,
        first_slice: image.slice.into(),
        slice_count: 1,
        swizzle: TextureSwizzleChannels::DEFAULT,
    }
}

/// The `steps` without those that set what is set, which Metal's validation calls redundant and
/// stops at. `at` is the index a step sets, and none where it sets nothing.
fn changing<Step: PartialEq>(steps: Vec<Step>, at: impl Fn(&Step) -> Option<u32>) -> Vec<Step> {
    let mut changing: Vec<Step> = Vec::new();
    for step in steps {
        let set = at(&step).and_then(|index| {
            (changing.iter().rev())
                .find(|held| discriminant(*held) == discriminant(&step) && at(held) == Some(index))
        });
        if set != Some(&step) {
            changing.push(step);
        }
    }
    changing
}

/// What a copy between `texture` and a buffer takes of it.
fn plane(texture: usize) -> Plane {
    match texture {
        BOTH => Plane::Depth,
        STENCIL => Plane::Stencil,
        _ => Plane::Whole,
    }
}

impl Table {
    /// The objects of `row`. The images hold what is undefined, and the buffers their first words.
    pub(super) fn new(b: &mut Bench<'_>, row: u32, kinds: Kinds) -> Result<Self, Abort> {
        let bytes = |buffer| -> Vec<u8> {
            (first_words(kinds, buffer)
                .into_iter()
                .flat_map(u32::to_le_bytes))
            .collect()
        };
        let placed = match kinds.places {
            Some(row) => Some(Placed::new(b, row)?),
            None => None,
        };
        let place = |unit| placed.as_ref().and_then(|placed| placed.of(unit));
        let mut buffers = Vec::new();
        for buffer in 0..BUFFERS {
            if let Some(HeapPlace { heap, offset }) = place(Unit::Buffer(buffer)) {
                buffers.push(b.heap_buffer(heap, offset, u64::from(4 * WORDS))?);
                continue;
            }
            // The buffer under a texture is shared, private and managed by turns.
            let storage = match buffer {
                UNDER => row as usize % 3,
                other => other,
            };
            buffers.push(match storage {
                SHARED => b.buffer(&bytes(buffer))?,
                MANAGED => b.managed(&bytes(buffer))?,
                _ => {
                    let from = b.buffer(&bytes(buffer))?;
                    let into = b.private(4 * WORDS as usize)?;
                    b.render(&[copied(from, into)])?;
                    into
                }
            });
        }
        let size = [SIDE; 2];
        let mut textures = Vec::new();
        for (texture, format) in FORMATS.into_iter().enumerate() {
            let mut spec =
                TargetSpec::read(format, size).shaped(TargetShape::array(SLICES).leveled(LEVELS));
            spec.shader_write = true;
            spec.heap = place(Unit::Texture(texture));
            textures.push(b.target(&spec)?);
        }
        let over = OverBuffer::new(buffers[UNDER], 0, u64::from(4 * PITCH), u64::from(4 * SIDE));
        let mut laid = TargetSpec::read(FORMATS[CODES], size).over_buffer(over);
        laid.shader_write = true;
        textures.push(b.target(&laid)?);
        let mut loose = TargetSpec::read(FORMATS[FLOATS], size);
        loose.shader_write = true;
        if placed.is_some() {
            loose.heap = place(Unit::Texture(LOOSE));
        } else if row / 2 % 2 == 1 {
            let heap = HeapSpec::placement(HEAP, Storage::Private);
            let heap = b.heap(&heap.tracked(HazardTrackingMode::Tracked))?;
            loose = loose.placed(heap, 0);
        }
        textures.push(b.target(&loose)?);
        if kinds.deep {
            let mut depth = TargetSpec::read(PixelFormat::Depth32Float, size);
            depth.heap = place(Unit::Texture(DEPTH));
            textures.push(b.target(&depth.shaped(TargetShape::array(SLICES).leveled(LEVELS)))?);
            let mut both = TargetSpec::read(PixelFormat::Depth32FloatStencil8, size).viewed();
            both.heap = place(Unit::Texture(BOTH));
            let both = b.target(&both.shaped(TargetShape::array(SLICES)))?;
            let stencil = ViewRequest {
                slice_count: SLICES.into(),
                texture_type: TextureType::Type2DArray,
                ..one_image(Image {
                    texture: STENCIL,
                    level: 0,
                    slice: 0,
                })
            };
            textures.extend([both, b.view(both, &stencil)?]);
        }
        for format in PACKS.into_iter().filter(|_| kinds.blocks) {
            let spec = TargetSpec::read(format, size).unrendered();
            let shape = TargetShape::array(SLICES).leveled(PACK_LEVELS);
            textures.push(b.target(&spec.shaped(shape))?);
        }
        let mut views = Vec::new();
        for image in images(kinds) {
            views.push(match image.texture {
                LAID | LOOSE => textures[image.texture],
                // A view of the texture itself, as Metal takes no view of a format through another's.
                STENCIL => b.view(textures[BOTH], &one_image(image))?,
                texture => b.view(textures[texture], &one_image(image))?,
            });
        }
        Ok(Self {
            kinds,
            row,
            at_once: row % 2 == 1,
            textures,
            views,
            buffers,
            draws: Vec::new(),
            kernels: Vec::new(),
            storing: Vec::new(),
            fences: Fences::default(),
            states: Vec::new(),
            things: Things::default(),
        })
    }

    /// The texture `bound` is of, and the level and the slice it is there.
    pub(super) fn bound(&self, Bound { image, viewed }: Bound) -> (Handle, u32, u32) {
        let at = images(self.kinds).iter().position(|held| *held == image);
        match viewed {
            true => (self.views[at.expect("an image")], 0, 0),
            false => (self.textures[image.texture], image.level, image.slice),
        }
    }

    pub(super) fn placed(&self, bound: Bound, origin: [u32; 2]) -> (Handle, TexelPlace) {
        let (texture, level, slice) = self.bound(bound);
        let at = ReadAt::new(level, slice);
        (texture, TexelPlace { at, origin })
    }

    /// The fixture whose functions the row runs.
    fn fixture(&self) -> &'static str {
        match self.kinds {
            Kinds {
                tables: Some(_), ..
            } => TABLE_FIXTURE,
            Kinds { blocks: true, .. } => BLOCK_FIXTURE,
            Kinds { barriers: true, .. } => BARRIER_FIXTURE,
            Kinds { own: true, .. } => OWN_FIXTURE,
            Kinds { deep: true, .. } => DEEP_FIXTURE,
            _ => FIXTURE,
        }
    }

    pub(super) fn drawing(&mut self, b: &mut Bench<'_>, made: Drawn) -> Result<Handle, Abort> {
        if let Some((_, held)) = self.draws.iter().find(|(held, _)| *held == made) {
            return Ok(*held);
        }
        let mask = match made.masked {
            true => ColorWriteMask::RED.union(ColorWriteMask::BLUE),
            false => ColorWriteMask::ALL,
        };
        let colors: Vec<_> = (0..FORMATS.len())
            .map(|format| {
                made.targets[format].then(|| {
                    let mut state = ColorState::new(FORMATS[format]);
                    if format != 2 {
                        state = state.masked(mask);
                    }
                    if let Some(operation) = blends(format, made.blend) {
                        let mut blend = Blend::added(BlendFactor::One, BlendFactor::One);
                        (blend.rgb, blend.alpha) = (operation, operation);
                        state = state.blended(blend);
                    }
                    state
                })
            })
            .collect();
        let constants = constants(made.source, 0, made.keeps);
        let told = ConstantValue {
            at: ConstantAt::Index(3),
            data_type: DataType::UInt,
            bytes: made.told.to_le_bytes().to_vec(),
        };
        let vertex = match (made.told, made.deep) {
            (1.., _) => StageFunction::named("whole_told").specialized(std::slice::from_ref(&told)),
            (0, Some(_)) => StageFunction::named("whole_at"),
            (0, None) => StageFunction::named("whole"),
        };
        let fragment = match made.source {
            _ if made.told > 0 => "drawn_told",
            _ if self.kinds.tables.is_some() => "drawn_through",
            13.. => "drawn_of_samples",
            10.. => "drawn_of_targets",
            8 | 9 => "drawn_of_depths",
            _ => "drawn",
        };
        let fragment = StageFunction::named(fragment).specialized(&constants);
        // A pass of depths alone has no fragment function.
        let fragment = (made.targets != [false; 3]).then_some(fragment);
        let [depth, stencil] = made.deep.map_or([None; 2], formats);
        let spec = RenderPipelineSpec::of(vertex, fragment, &colors).depth_stencil(depth, stencil);
        let pipeline = b.pipeline(self.fixture(), &spec)?;
        self.draws.push((made, pipeline));
        Ok(pipeline)
    }

    fn storing(&mut self, b: &mut Bench<'_>, made: Storing) -> Result<Handle, Abort> {
        if let Some((_, held)) = self.storing.iter().find(|(held, _)| *held == made) {
            return Ok(*held);
        }
        let colors: Vec<_> = (0..FORMATS.len())
            .map(|format| made.targets[format].then(|| ColorState::new(FORMATS[format])))
            .collect();
        let [source, target] = made.kinds;
        let constants = constants(source, target, false);
        let vertex = StageFunction::named("stored").specialized(&constants);
        let [depth, stencil] = made.deep.map_or([None; 2], formats);
        let mut spec = RenderPipelineSpec::of(vertex, None, &colors).depth_stencil(depth, stencil);
        spec.rasterization = false;
        let pipeline = b.pipeline(self.fixture(), &spec)?;
        self.storing.push((made, pipeline));
        Ok(pipeline)
    }

    /// The steps of a draw whose vertex function stores.
    fn stores(
        &mut self,
        b: &mut Bench<'_>,
        (from, into): (At, At),
        (salt, area): (u32, Area),
        (targets, deep): ([bool; 3], Option<usize>),
    ) -> Result<Vec<RenderStep>, Abort> {
        let made = Storing {
            kinds: [from.kind(), into.kind()],
            targets,
            deep,
        };
        let mut steps = vec![
            RenderStep::Pipeline(self.storing(b, made)?),
            RenderStep::VertexBytes {
                bytes: self.step(from, salt, Some(into), area.origin),
                index: 0,
            },
        ];
        for (at, texture, buffer) in [(from, 0, 1), (into, 4, 2)] {
            steps.extend(match at {
                At::Place | At::Own(_) => None,
                At::Texels(bound) | At::Sampled(bound) => Some(RenderStep::VertexTexture {
                    texture: self.bound(bound).0,
                    index: texture + slot(at.kind()),
                }),
                At::Words(held, _) => Some(RenderStep::VertexBuffer {
                    buffer: self.buffers[held],
                    offset: 0,
                    index: buffer,
                }),
            });
        }
        let [width, height] = area.size;
        steps.push(RenderStep::Draw {
            primitive: PrimitiveType::Point,
            first: 0,
            count: width,
            instances: height,
        });
        Ok(steps)
    }

    /// The steps that give a draw's vertex function what it reads for the fragments.
    fn tells(&self, (at, [x, y]): Told) -> [RenderStep; 2] {
        let (binding, words) = match at {
            At::Words(buffer, first) => (
                RenderStep::vertex_buffer(self.buffers[buffer], 1),
                [0, 0, 0, 0, first, 0],
            ),
            At::Texels(bound) => {
                let (texture, level, slice) = self.bound(bound);
                let index = slot(at.kind());
                let binding = RenderStep::VertexTexture { texture, index };
                (binding, [x, y, level, slice, 0, 0])
            }
            _ => unreachable!("a vertex function hands on a word"),
        };
        let bytes = words.into_iter().flat_map(u32::to_le_bytes).collect();
        [binding, RenderStep::VertexBytes { bytes, index: 3 }]
    }

    /// The barrier `of` what the vertex functions so far stored.
    fn barrier(&self, of: Ordered, before: Before) -> RenderStep {
        let (after, before) = (RenderStages::VERTEX, before.stages());
        if let Some(scope) = of.scope() {
            return RenderStep::BarrierScope {
                scope,
                after,
                before,
            };
        }
        let mut resources = Vec::new();
        for memory in of.named() {
            let texture = |texture| StepResource::Texture(texture);
            match memory {
                Memory::Buffer(buffer) => {
                    resources.push(StepResource::Buffer(self.buffers[buffer]));
                    // The words under a texture, which either may have been stored through.
                    resources.extend((buffer == UNDER).then(|| texture(self.textures[LAID])));
                }
                // The texture, and the view that may have been stored through.
                Memory::Image(image) => {
                    let bound = |viewed| texture(self.bound(Bound { image, viewed }).0);
                    resources.push(bound(false));
                    resources.extend((bound(true) != bound(false)).then(|| bound(true)));
                }
            }
        }
        // Two images of one texture name it once.
        let mut named: Vec<StepResource> = Vec::new();
        for resource in resources {
            if !named.contains(&resource) {
                named.push(resource);
            }
        }
        RenderStep::BarrierResources {
            resources: named,
            after,
            before,
        }
    }

    fn state(&mut self, b: &mut Bench<'_>, made: DepthStencilDescriptor) -> Result<Handle, Abort> {
        if let Some((_, held)) = self.states.iter().find(|(held, _)| *held == made) {
            return Ok(*held);
        }
        let state = b.depth_state(&made)?;
        self.states.push((made, state));
        Ok(state)
    }

    pub(super) fn moving(&mut self, b: &mut Bench<'_>, made: [u32; 2]) -> Result<Handle, Abort> {
        if let Some((_, held)) = self.kernels.iter().find(|(held, _)| *held == made) {
            return Ok(*held);
        }
        let [source, target] = made;
        let name = match source {
            _ if self.kinds.tables.is_some() => "moved_through",
            13.. => "moved_of_samples",
            8.. => "moved_of_depths",
            _ => "moved",
        };
        let constants = constants(source, target, false);
        let pipeline = b.kernel_with(self.fixture(), name, &constants)?;
        self.kernels.push((made, pipeline));
        Ok(pipeline)
    }

    /// The bytes of the shader's `Step`.
    pub(super) fn step(&self, from: At, salt: u32, into: Option<At>, origin: [u32; 2]) -> Vec<u8> {
        let mut words = [0; 10];
        words[0] = salt;
        match from {
            At::Place | At::Own(_) => {}
            At::Texels(bound) | At::Sampled(bound) => {
                let (_, level, slice) = self.bound(bound);
                words[1..4].copy_from_slice(&[bound.image.side() - 1, level, slice]);
            }
            At::Words(_, first) => words[4] = first,
        }
        match into {
            Some(At::Texels(bound)) => {
                let (_, level, slice) = self.bound(bound);
                words[6..8].copy_from_slice(&[level, slice]);
            }
            Some(At::Words(_, first)) => words[5] = first,
            Some(At::Place | At::Own(_) | At::Sampled(_)) | None => {}
        }
        words[8..].copy_from_slice(&origin);
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    pub(super) fn encoded(
        &mut self,
        b: &mut Bench<'_>,
        encoder: &Encoder,
        commands: &[Command],
    ) -> Result<RenderWork, Abort> {
        Ok(match encoder {
            Encoder::Pass {
                targets,
                deep,
                children,
                ..
            } => self.pass(b, (targets, deep.as_ref()), *children, commands)?,
            Encoder::Kernels { concurrent } => self.dispatches(b, *concurrent, commands)?,
            Encoder::Blits => RenderWork::Blit(BlitPass::new(
                commands.iter().map(|command| self.blit(command)).collect(),
            )),
            Encoder::Host {
                buffer,
                first,
                count,
                salt,
            } => RenderWork::ModifyBuffer {
                buffer: self.buffers[*buffer],
                offset: u64::from(4 * first),
                bytes: (host_words(self.kinds, *buffer, *first, *count, *salt).into_iter())
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            },
            Encoder::Anew(object) => RenderWork::Release(match object {
                Object::Texture => Released::Texture(self.textures[LOOSE]),
                Object::Buffer => Released::Buffer(self.buffers[SHARED]),
            }),
        })
    }

    pub(super) fn pass(
        &mut self,
        b: &mut Bench<'_>,
        (targets, deep): (&[Option<Target>; 3], Option<&Deep>),
        children: usize,
        draws: &[Command],
    ) -> Result<RenderWork, Abort> {
        let action = |stored| match stored {
            true => StoreAction::Store,
            false => StoreAction::DontCare,
        };
        let colors = (targets.iter().enumerate()).map(|(format, target)| {
            let Some(target) = target else {
                return PassColor::none();
            };
            let (texture, level, slice) = self.bound(target.into);
            let clear = target.clear.map(|channel| match format {
                CODES => f64::from(channel) / 255.0,
                _ => f64::from(channel),
            });
            let mut color = PassColor::cleared(texture, clear);
            color.load = target.load;
            color.store = action(target.stored);
            color.placed(AttachmentPlace {
                level,
                slice,
                ..AttachmentPlace::BASE
            })
        });
        let mut made = RenderPass::clearing(colors.collect());
        if let Some(deep) = deep {
            let (texture, level, slice) = self.bound(deep.into);
            let place = AttachmentPlace {
                level,
                slice,
                ..AttachmentPlace::BASE
            };
            let clear = f64::from(deep.depth.clear) / f64::from(FAR);
            let mut depth = PassDepth::cleared(texture, clear).stored(action(deep.depth.stored));
            (depth.load, depth.place) = (deep.depth.load, place);
            made = made.with_depth(depth);
            if let Some(kept) = deep.stencil {
                let mut stencil = PassStencil::cleared(texture, kept.clear);
                stencil.store = action(kept.stored);
                (stencil.load, stencil.place) = (kept.load, place);
                made = made.with_stencil(stencil);
            }
        }
        let there = targets.map(|target| target.is_some());
        let mut steps = Vec::new();
        let one_table = self.kinds.one_table();
        if one_table == Some(true) {
            self.begins_things(b)?;
        }
        for draw in draws {
            let of = deep.map(|deep| deep.into.image.texture);
            let (from, told, salt, blend, masked, area, keeps, tests) = match *draw {
                Command::Draw {
                    from,
                    told,
                    salt,
                    blend,
                    masked,
                    area,
                    keeps,
                    tests,
                } => (from, told, salt, blend, masked, area, keeps, tests),
                Command::Store {
                    from,
                    salt,
                    into,
                    area,
                } => {
                    steps.extend(self.stores(b, (from, into), (salt, area), (there, of))?);
                    continue;
                }
                Command::Barrier { of, before } => {
                    steps.push(self.barrier(of, before));
                    continue;
                }
                _ => unreachable!("no command of a pass"),
            };
            let pipeline = Drawn {
                source: from.kind(),
                keeps: keeps.is_some(),
                targets: there,
                blend,
                masked,
                deep: of,
                told: told.map_or(0, |(at, _)| at.kind()),
            };
            steps.push(RenderStep::Pipeline(self.drawing(b, pipeline)?));
            if let Some(tests) = tests {
                steps.extend([
                    RenderStep::DepthStencilState(self.state(b, tests.state)?),
                    RenderStep::StencilReference(tests.reference),
                ]);
            }
            if tests.is_some() || told.is_some() {
                let at = tests.map_or(0, |tests| tests.at);
                steps.push(RenderStep::VertexBytes {
                    bytes: (at as f32 / FAR as f32).to_le_bytes().to_vec(),
                    index: 0,
                });
            }
            steps.extend(told.into_iter().flat_map(|told| self.tells(told)));
            // A pass of depths alone has no fragment function to read any of it.
            if there != [false; 3] {
                let kept = keeps.map(|(buffer, first)| At::Words(buffer, first));
                let mut bytes = self.step(from, salt, kept, [0; 2]);
                // A draw that reads and writes nothing in memory has no table: Metal's validation
                // layer names a binding that no draw takes.
                let named = [Some(from), kept].into_iter().flatten();
                let named =
                    one_table.filter(|_| named.filter_map(|at| self.resource(at)).count() > 0);
                if one_table.is_some() && named.is_none() {
                    bytes.extend([0; 8]);
                }
                if let Some(one) = named {
                    let (table, places) = self.finds(b, one, (from, kept))?;
                    bytes.extend(places);
                    steps.extend((self.things.says(one)).map(used_in_fragments));
                    steps.push(RenderStep::FragmentBuffer {
                        buffer: table,
                        offset: 0,
                        index: 1,
                    });
                }
                steps.push(RenderStep::FragmentBytes { bytes, index: 0 });
                let kind = from.kind();
                match from {
                    _ if one_table.is_some() => {}
                    At::Place | At::Own(_) => {}
                    At::Texels(bound) | At::Sampled(bound) => {
                        steps.push(RenderStep::FragmentTexture {
                            texture: self.bound(bound).0,
                            index: slot(kind),
                        })
                    }
                    At::Words(buffer, _) => steps.push(RenderStep::FragmentBuffer {
                        buffer: self.buffers[buffer],
                        offset: 0,
                        index: 1,
                    }),
                }
                if let Some((buffer, _)) = keeps.filter(|_| one_table.is_none()) {
                    steps.push(RenderStep::FragmentBuffer {
                        buffer: self.buffers[buffer],
                        offset: 0,
                        index: 2,
                    });
                }
            }
            let Area { origin, size } = area;
            let [x, y, width, height] = [origin[0], origin[1], size[0], size[1]].map(u64::from);
            steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            });
        }
        let changing = |steps| {
            changing(steps, |step| match step {
                RenderStep::FragmentTexture { index, .. }
                | RenderStep::FragmentBuffer { index, .. }
                | RenderStep::FragmentBytes { index, .. }
                | RenderStep::VertexTexture { index, .. }
                | RenderStep::VertexBuffer { index, .. }
                | RenderStep::VertexBytes { index, .. } => Some(*index),
                RenderStep::Draw { .. }
                | RenderStep::UseResourceInStages { .. }
                | RenderStep::BarrierScope { .. }
                | RenderStep::BarrierResources { .. } => None,
                _ => Some(0),
            })
        };
        if one_table == Some(true) {
            let used = self.things.says(false).map(used_in_fragments);
            steps = used.chain(steps).collect();
        }
        if children == 0 {
            return Ok(RenderWork::Pass(made.drawing(changing(steps))));
        }
        // Each child has as many draws as another or one more, and all their steps.
        let draws_of = |child: usize| child * draws.len() / children;
        let mut split: Vec<Vec<RenderStep>> = vec![Vec::new(); children];
        let mut drawn = 0;
        for step in steps {
            let child = (0..children).rev().find(|&child| draws_of(child) <= drawn);
            drawn += usize::from(matches!(step, RenderStep::Draw { .. }));
            split[child.expect("the first begins at none")].push(step);
        }
        let split = split.into_iter().map(changing).collect();
        Ok(RenderWork::Pass(made.drawing_in_children(split)))
    }

    pub(super) fn resource(&self, at: At) -> Option<PassResource> {
        match at {
            At::Place | At::Own(_) => None,
            At::Texels(bound) | At::Sampled(bound) => {
                Some(PassResource::Texture(self.bound(bound).0))
            }
            At::Words(buffer, _) => Some(PassResource::Buffer(self.buffers[buffer])),
        }
    }

    pub(super) fn dispatches(
        &mut self,
        b: &mut Bench<'_>,
        concurrent: bool,
        dispatches: &[Command],
    ) -> Result<RenderWork, Abort> {
        let mut steps = Vec::new();
        let one_table = self.kinds.one_table();
        if one_table == Some(true) {
            self.begins_things(b)?;
        }
        // What the dispatches since the last barrier read and wrote.
        let (mut read, mut written) = (Vec::new(), Vec::new());
        for (at, dispatch) in dispatches.iter().enumerate() {
            let Command::Dispatch {
                from,
                salt,
                into,
                area,
            } = *dispatch
            else {
                unreachable!("a compute encoder has dispatches alone")
            };
            let reaches = |held: &[At], one: At| {
                (one.memory()).is_some_and(|one| held.iter().any(|at| at.memory() == Some(one)))
            };
            if concurrent
                && (reaches(&read, into) || reaches(&written, into) || reaches(&written, from))
            {
                steps.push(match at % 2 {
                    0 => ComputeStep::BarrierScope { scope: EVERYTHING },
                    _ => ComputeStep::BarrierResources {
                        resources: (read.iter().chain(&written))
                            .filter_map(|at| self.resource(*at))
                            .collect(),
                    },
                });
                (read, written) = (Vec::new(), Vec::new());
            }
            read.push(from);
            written.push(into);
            let pipeline = self.moving(b, [from.kind(), into.kind()])?;
            steps.push(ComputeStep::Pipeline(pipeline));
            let mut bytes = self.step(from, salt, Some(into), area.origin);
            if let Some(one) = one_table {
                let (table, places) = self.finds(b, one, (from, Some(into)))?;
                bytes.extend(places);
                steps.extend((self.things.says(one)).map(used_in_kernels));
                steps.push(ComputeStep::Buffer {
                    buffer: table,
                    offset: 0,
                    index: 1,
                });
            }
            steps.push(ComputeStep::Bytes { bytes, index: 0 });
            for (at, texture, buffer) in [(from, 0, 1), (into, 4, 2)] {
                match at {
                    _ if one_table.is_some() => {}
                    At::Place | At::Own(_) => {}
                    At::Texels(bound) | At::Sampled(bound) => steps.push(ComputeStep::Texture {
                        texture: self.bound(bound).0,
                        index: texture + slot(at.kind()),
                    }),
                    At::Words(held, _) => steps.push(ComputeStep::Buffer {
                        buffer: self.buffers[held],
                        offset: 0,
                        index: buffer,
                    }),
                }
            }
            let [width, height] = area.size;
            steps.push(ComputeStep::DispatchThreads {
                grid: [width, height, 1],
                threads: [4, 4, 1],
            });
        }
        let steps = changing(steps, |step| match step {
            ComputeStep::Texture { index, .. }
            | ComputeStep::Buffer { index, .. }
            | ComputeStep::Bytes { index, .. } => Some(*index),
            ComputeStep::Pipeline(_) => Some(0),
            _ => None,
        });
        let steps = match one_table {
            Some(true) => (self.things.says(false).map(used_in_kernels))
                .chain(steps)
                .collect(),
            _ => steps,
        };
        let dispatching = match concurrent {
            true => Dispatching::Concurrent,
            false => Dispatching::Serial,
        };
        Ok(RenderWork::Compute { dispatching, steps })
    }

    pub(super) fn blit(&self, command: &Command) -> BlitStep {
        match *command {
            Command::Draw { .. }
            | Command::Dispatch { .. }
            | Command::Store { .. }
            | Command::Barrier { .. } => unreachable!("a blit encoder has blits alone"),
            Command::Bytes { from, into, count } => BlitStep::Bytes {
                from: self.buffers[from.0],
                from_offset: u64::from(4 * from.1),
                into: self.buffers[into.0],
                into_offset: u64::from(4 * into.1),
                length: u64::from(4 * count),
            },
            Command::Fill {
                buffer: (buffer, first),
                count,
                value,
            } => BlitStep::Fill {
                buffer: self.buffers[buffer],
                offset: u64::from(4 * first),
                length: u64::from(4 * count),
                value,
            },
            Command::Rows {
                buffer: (buffer, first),
                pitch,
                image,
                area,
                inward,
            } => {
                let rows = BufferRows {
                    buffer: self.buffers[buffer],
                    offset: u64::from(4 * first),
                    row_pitch: 4 * pitch,
                };
                let (texture, place) = self.placed(image, area.origin);
                match inward {
                    true => BlitStep::In {
                        from: rows,
                        size: area.size,
                        into: texture,
                        into_place: place,
                        plane: plane(image.image.texture),
                    },
                    false => BlitStep::Out {
                        from: texture,
                        from_place: place,
                        size: area.size,
                        into: rows,
                        plane: plane(image.image.texture),
                    },
                }
            }
            Command::Across {
                from,
                area,
                into,
                origin,
            } => {
                let (from, from_place) = self.placed(from, area.origin);
                let (into, into_place) = self.placed(into, origin);
                BlitStep::Across {
                    from,
                    from_place,
                    size: area.size,
                    into,
                    into_place,
                }
            }
            Command::Mipmaps(texture) => BlitStep::Mipmaps(self.textures[texture]),
        }
    }

    pub(super) fn committed(&self, b: &mut Bench<'_>, queued: &[Queued]) -> Result<(), Abort> {
        match self.at_once {
            true => b.render_as_encoded(queued),
            false => b.render_on_queues(queued),
        }
    }

    /// The blocks of a compressed `image`.
    fn blocks_of(&self, b: &mut Bench<'_>, image: Image) -> Result<Vec<u8>, Abort> {
        let row_pitch = 4 * wide(image.format()) * along(image);
        // As many rows as texels, which is past what the blocks need.
        let length = (row_pitch * image.side()) as usize;
        let into = b.zeroed(length)?;
        let whole = Bound {
            image,
            viewed: false,
        };
        let (from, from_place) = self.placed(whole, [0; 2]);
        let out = BlitStep::Out {
            from,
            from_place,
            size: [image.side(); 2],
            into: BufferRows {
                buffer: into,
                offset: 0,
                row_pitch,
            },
            plane: Plane::Whole,
        };
        b.render(&[RenderWork::Blit(BlitPass::new(vec![out]))])?;
        let mut bytes = b.read(into, length)?;
        bytes.truncate((row_pitch * along(image)) as usize);
        Ok(bytes)
    }

    /// The bytes of each image and each buffer behind `turns`, what is undefined as zeros.
    pub(super) fn left(
        &mut self,
        b: &mut Bench<'_>,
        turns: &[Turn],
        held: &Held,
    ) -> Result<Vec<Vec<u8>>, Abort> {
        if self.kinds.queues {
            self.on_three_queues(b, turns)?;
        } else {
            self.queued(b, turns)?;
        }
        self.read(b, held)
    }

    /// Runs `turns` on three queues.
    fn on_three_queues(&mut self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<(), Abort> {
        let orders = Orders::of(self.row, turns, self.at_once);
        let placed = orders.placed(turns, |turn| self.work(b, turn))?;
        let queued: Vec<_> = (placed.iter())
            .map(|(queue, work)| OnQueue {
                queue: *queue,
                work,
            })
            .collect();
        b.queued(
            &queued,
            match self.at_once {
                true => CommitsAt::AsEncoded,
                false => CommitsAt::AfterTheLast,
            },
        )
    }

    /// The encoder of `turn`, or none where it has nothing.
    fn work(&mut self, b: &mut Bench<'_>, turn: &Turn) -> Result<Option<RenderWork>, Abort> {
        let Some(encoder) = &turn.drawn else {
            return Ok(None);
        };
        let bare =
            turn.sets.is_empty() && matches!(encoder, Encoder::Kernels { .. } | Encoder::Blits);
        if bare {
            return Ok(None);
        }
        let work = self.encoded(b, encoder, &turn.sets)?;
        Ok(Some(match self.kinds.places {
            Some(row) => (self.fences).around(b, row, (encoder, &turn.sets), work)?,
            None => work,
        }))
    }

    /// Runs `turns` on one queue.
    fn queued(&mut self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<(), Abort> {
        let mut queued: Vec<Queued> = Vec::new();
        for turn in turns {
            let Some(encoder) = &turn.drawn else { continue };
            let host = matches!(encoder, Encoder::Host { .. });
            if host && !queued.is_empty() {
                self.committed(b, &queued)?;
                self.things.through();
                queued.clear();
            }
            if turn.begins || queued.is_empty() {
                queued.push(Queued {
                    other: false,
                    work: Vec::new(),
                });
            }
            let work = self.work(b, turn)?;
            let written = self.things.written();
            (queued.last_mut().expect("one at least").work).extend(written.chain(work));
        }
        queued.retain(|queued| !queued.work.is_empty());
        if !queued.is_empty() {
            self.committed(b, &queued)?;
        }
        Ok(())
    }

    fn read(&self, b: &mut Bench<'_>, held: &Held) -> Result<Vec<Vec<u8>>, Abort> {
        let mut left = Vec::new();
        let known = shown(held);
        for (image, known) in images(self.kinds).into_iter().zip(&known) {
            // What a place holds of an image nothing wrote there is not looked at.
            if self.kinds.places.is_some() && known.iter().all(Option::is_none) {
                left.push(vec![0; 4 * known.len()]);
                continue;
            }
            if image.texture >= PACKED {
                left.push(self.blocks_of(b, image)?);
                continue;
            }
            let lanes = wide(image.format());
            let place = match image.texture {
                LAID | LOOSE => ReadAt::BASE,
                _ => ReadAt::new(image.level, image.slice),
            };
            let (texture, size) = (self.textures[image.texture], [image.side(); 2]);
            let (texture, element) = match image.texture {
                STENCIL => (self.textures[BOTH], Element::U8),
                _ => (texture, Element::U32),
            };
            let bytes =
                b.texels_at(texture, (place, plane(image.texture)), size, element, lanes)?;
            left.push(match image.texture {
                STENCIL => (bytes.into_iter())
                    .flat_map(|stencil| u32::from(stencil).to_le_bytes())
                    .collect(),
                _ => bytes,
            });
        }
        for &buffer in &self.buffers {
            let into = b.zeroed(4 * WORDS as usize)?;
            b.render(&[copied(buffer, into)])?;
            left.push(b.read(into, 4 * WORDS as usize)?);
        }
        for (bytes, known) in left.iter_mut().zip(known) {
            for (bytes, known) in bytes.chunks_mut(4).zip(known) {
                if known.is_none() {
                    bytes.fill(0);
                }
            }
        }
        Ok(left)
    }
}

/// What a compute encoder says of a resource its functions find in a table.
fn used_in_kernels((resource, usage): (PassResource, u64)) -> ComputeStep {
    ComputeStep::UseResource { resource, usage }
}

/// What a pass says of a resource its fragment functions find in a table, of the usage a compute
/// encoder says.
fn used_in_fragments((resource, usage): (PassResource, u64)) -> RenderStep {
    let usages = [
        (USAGE_READ, ResourceUsage::READ),
        (USAGE_WRITE, ResourceUsage::WRITE),
    ];
    RenderStep::UseResourceInStages {
        resource: match resource {
            PassResource::Buffer(buffer) => StepResource::Buffer(buffer),
            PassResource::Texture(texture) => StepResource::Texture(texture),
            PassResource::Commands(commands) => StepResource::Commands(commands),
        },
        usage: (usages.into_iter())
            .filter(|(bit, _)| usage & bit != 0)
            .map(|(_, usage)| usage)
            .reduce(ResourceUsage::union)
            .expect("a use reads or writes"),
        stages: RenderStages::FRAGMENT,
    }
}

/// A buffer whole into another.
pub(super) fn copied(from: Handle, into: Handle) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length: u64::from(4 * WORDS),
    }
}

/// Where the shader takes a texture of `kind`.
pub(super) fn slot(kind: u32) -> u32 {
    match kind {
        1 | 2 => 0,
        3 => 1,
        4 | 5 => 2,
        6 => 3,
        13 | 15 => 10,
        14 | 16 => 11,
        deep => deep,
    }
}

/// The words of each image and each buffer.
pub(super) fn shown(held: &Held) -> Vec<Vec<Option<u32>>> {
    (images(held.kinds)
        .into_iter()
        .map(|image| held.bytes(image)))
    .chain(held.buffers.iter().cloned())
    .collect()
}

/// The bytes [`Table::left`] would read of `held`.
pub(super) fn right(held: &Held) -> Vec<Vec<u8>> {
    (shown(held).into_iter())
        .map(|words| {
            words
                .into_iter()
                .flat_map(|word| word.unwrap_or(0).to_le_bytes())
                .collect()
        })
        .collect()
}

/// A line of each image and each buffer: which it is, and `of` its bytes.
pub(super) fn lines(kinds: Kinds, all: &[Vec<u8>], of: impl Fn(&[u8]) -> String) -> Vec<String> {
    let images = images(kinds).into_iter().map(|image| format!("{image:?}"));
    (images
        .chain((0..BUFFERS).map(|buffer| format!("buffer {buffer}")))
        .zip(all))
    .map(|(name, bytes)| format!("{name} {}", of(bytes)))
    .collect()
}

/// The hash of `bytes` (FNV-1a).
pub(super) fn hashed(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}
