//! The runtime's side of [`crate::tiled_textures`]: each row's sequence through the runtime's
//! Metal-shaped API, its texture made by `Buffer::new_tiled_texture`. The runtime's refusal of
//! that make, `Refusal::TiledTextureNotShared`, is its spelling of Metal's nil, which the
//! refusal's documentation names.

use super::work::{read_buffer, write};
use super::{waited_for, RtDevice, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle};
use crate::tiled_textures::{
    Content, Row, Seen, Stage, HEIGHT, LENGTH, LEVELS_LENGTH, ROW, TEXELS, WIDTH,
};
use metal2vulkan::metal::PixelFormat;
use metal2vulkan_runtime as rt;
use std::time::Duration;

/// How long a row whose first use waits on an event lets the GPU run before the CPU reads the
/// buffer, as the probe let it.
const WHILE_WAITING: Duration = Duration::from_millis(200);

/// What a device that keeps one copy of a Managed buffer lacks for the row the 5300M answered.
const TWO_COPIES: &str = "a device copy of each Managed buffer (Device::has_unified_memory \
                          false): the row asks what a device that keeps two copies answers";

/// What a device that keeps two copies of a Managed buffer lacks for the row the UHD 630
/// answered.
const ONE_COPY: &str = "unified memory (Device::has_unified_memory true): the row asks what a \
                        device that keeps one copy of a Managed buffer answers";

/// The texture's region, whole.
const WHOLE: rt::Region = rt::Region {
    origin: [0; 3],
    size: [WIDTH, HEIGHT, 1],
};

/// The width and height of `level`.
const fn extent(level: u32) -> [u32; 2] {
    [WIDTH >> level, HEIGHT >> level]
}

/// The bytes of `level`'s texels, packed.
const fn level_bytes(level: u32) -> usize {
    let [width, height] = extent(level);
    (width * height * 4) as usize
}

/// A Shared buffer of `length` bytes, with the block it lies in.
fn shared(on: &RtDevice, length: u64) -> Answer<(rt::Buffer, rt::Block)> {
    let of_rt = |error: rt::Error| on.failure(&error);
    let block = (on.device.take_block(rt::MemoryClass::Shared, length)).map_err(of_rt)?;
    let buffer = (on.device.new_buffer(block.id, 0, length, Some(0))).map_err(of_rt)?;
    Ok((buffer, block))
}

/// The descriptor of a row's texture in `format`, of `storage`, with `usage` beside shader-read.
fn descriptor(
    format: PixelFormat,
    storage: rt::StorageMode,
    usage: rt::TextureUsage,
) -> rt::TextureDescriptor {
    let mut d = rt::TextureDescriptor::new(rt::TextureType::Type2D, format, WIDTH, HEIGHT);
    d.usage = rt::TextureUsage::SHADER_READ | usage;
    d.storage_mode = storage;
    d
}

/// Metal's name of `mode`.
fn mode_name(mode: rt::StorageMode) -> &'static str {
    match mode {
        rt::StorageMode::Shared => "Shared",
        rt::StorageMode::Managed => "Managed",
        rt::StorageMode::Private => "Private",
        rt::StorageMode::Memoryless => "Memoryless",
    }
}

/// One row's sequence: its buffer holding A, its tiled texture, its queue, and a Shared buffer a
/// use blits the texture into, each level at a multiple of [`TEXELS`].
struct Sequence<'a> {
    on: &'a RtDevice,
    /// The row, whose contents and levels the sequence writes and reads.
    row: Row,
    buffer: rt::Buffer,
    /// The buffer's bytes.
    length: u64,
    texture: rt::Texture,
    /// The texture's levels.
    levels: u32,
    queue: rt::CommandQueue,
    out: rt::Buffer,
    /// Every block the sequence took, and every other texture it made, held until it ends.
    blocks: Vec<rt::Block>,
    textures: Vec<rt::Texture>,
}

impl<'a> Sequence<'a> {
    /// `row`'s buffer, of [`LENGTH`] bytes or, for a texture of more levels, [`LEVELS_LENGTH`], A
    /// written over it, and the tiled texture of the row's format and levels over it with `usage`
    /// added.
    fn new(on: &'a RtDevice, row: Row, usage: rt::TextureUsage) -> Answer<Self> {
        let (levels, length) = match row.levels() {
            1 => (1, LENGTH),
            levels => (levels, LEVELS_LENGTH),
        };
        let of_rt = |error: rt::Error| on.failure(&error);
        let (buffer, bytes) = shared(on, length)?;
        write(&buffer, &row.bytes(Content::A, length as usize))?;
        let mut d = descriptor(row.pixel_format(), rt::StorageMode::Managed, usage);
        d.mipmap_level_count = levels;
        let index = on.texture_index(d.pixel_format, d.usage);
        let texture = (buffer.new_tiled_texture(&d, index, 0, ROW)).map_err(of_rt)?;
        let queue = (on.device.new_command_queue(4)).map_err(of_rt)?;
        let (out, out_block) = shared(on, TEXELS as u64 * u64::from(levels))?;
        Ok(Sequence {
            on,
            row,
            buffer,
            length,
            texture,
            levels,
            queue,
            out,
            blocks: vec![bytes, out_block],
            textures: Vec::new(),
        })
    }

    fn of_rt(&self) -> impl Fn(rt::Error) -> Failure + '_ {
        move |error: rt::Error| self.on.failure(&error)
    }

    /// A new command buffer of the sequence's queue.
    fn command_buffer(&self) -> Answer<rt::CommandBuffer> {
        self.queue.command_buffer().map_err(self.of_rt())
    }

    /// Commits `command_buffer` and waits for it, which must complete with no error.
    fn run(&self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        command_buffer.commit().map_err(self.of_rt())?;
        self.completed(command_buffer)
    }

    /// Waits for `command_buffer`, committed, which must complete with no error.
    fn completed(&self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        match waited_for(command_buffer, WAIT) {
            Some(_) => match command_buffer.error() {
                None => Ok(()),
                Some(error) => Err(Failure::named("CommandBufferError", format!("{error:?}"))),
            },
            None => Err(Failure::named(
                "NeverCompleted",
                "a command buffer of the sequence",
            )),
        }
    }

    /// Encodes a use into `command_buffer`: a blit of the whole texture into the sequence's Shared
    /// buffer, one copy a level.
    fn encode_use(&self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        let mut blit = command_buffer
            .blit_command_encoder()
            .map_err(self.of_rt())?;
        for level in 0..self.levels {
            let [width, height] = extent(level);
            let layout = rt::BufferLayout {
                offset: TEXELS as u64 * u64::from(level),
                bytes_per_row: u64::from(width) * 4,
                bytes_per_image: 0,
            };
            let place = rt::TexturePlace {
                level,
                ..rt::TexturePlace::default()
            };
            let size = [width, height, 1];
            (blit.copy_from_texture_to_buffer(&self.texture, place, size, &self.out, layout))
                .map_err(self.of_rt())?;
        }
        blit.end_encoding();
        Ok(())
    }

    /// What the last use read.
    fn used(&self) -> Answer<Seen> {
        Ok(Seen::of(&read_buffer(&self.out, 0, TEXELS)?))
    }

    /// What the last use read of each level.
    fn used_levels(&self) -> Answer<Vec<Seen>> {
        let levels = (0..self.levels)
            .map(|level| {
                let at = TEXELS as u64 * u64::from(level);
                read_buffer(&self.out, at, level_bytes(level))
            })
            .collect::<Answer<Vec<_>>>()?;
        Ok(self.row.seen(&levels))
    }

    /// A use in a command buffer of its own, run: what it read of each level.
    fn read_levels(&self) -> Answer<Vec<Seen>> {
        let command_buffer = self.command_buffer()?;
        self.encode_use(&command_buffer)?;
        self.run(&command_buffer)?;
        self.used_levels()
    }

    /// A use in a command buffer of its own, run: what it read.
    fn read(&self) -> Answer<Seen> {
        let command_buffer = self.command_buffer()?;
        self.encode_use(&command_buffer)?;
        self.run(&command_buffer)?;
        self.used()
    }

    /// What the buffer holds, as the CPU reads it.
    fn held(&self) -> Answer<Seen> {
        Ok(Seen::of(&read_buffer(
            &self.buffer,
            0,
            self.length as usize,
        )?))
    }

    /// `content` written over the whole buffer, with no call.
    fn write(&self, content: Content) -> Answer<()> {
        write(&self.buffer, &self.row.bytes(content, self.length as usize))
    }

    /// `didModifyData`.
    fn did_modify_data(&self) -> Answer<()> {
        self.texture.did_modify_data().map_err(self.of_rt())
    }

    /// Encodes into `command_buffer` a blit of `content` from a new Shared buffer over the whole
    /// buffer.
    fn encode_blit_into_the_buffer(
        &mut self,
        command_buffer: &rt::CommandBuffer,
        content: Content,
    ) -> Answer<()> {
        let (source, block) = shared(self.on, self.length)?;
        write(&source, &content.bytes(self.length as usize))?;
        self.blocks.push(block);
        let mut blit = command_buffer
            .blit_command_encoder()
            .map_err(self.of_rt())?;
        (blit.copy_from_buffer_to_buffer(&source, 0, &self.buffer, 0, self.length))
            .map_err(self.of_rt())?;
        blit.end_encoding();
        Ok(())
    }

    /// getBytes of the whole texture.
    fn get_bytes(&self) -> Answer<Seen> {
        let mut bytes = vec![0; TEXELS];
        let row = u64::from(WIDTH) * 4;
        (self.texture.get_bytes(&mut bytes, row, 0, WHOLE, 0, 0)).map_err(self.of_rt())?;
        Ok(Seen::of(&bytes))
    }

    /// getBytes of each level, whole.
    fn get_bytes_of_levels(&self) -> Answer<Vec<Seen>> {
        let levels = (0..self.levels)
            .map(|level| {
                let [width, height] = extent(level);
                let mut bytes = vec![0; level_bytes(level)];
                let region = rt::Region {
                    origin: [0; 3],
                    size: [width, height, 1],
                };
                let row = u64::from(width) * 4;
                (self.texture.get_bytes(&mut bytes, row, 0, region, level, 0))
                    .map_err(self.of_rt())?;
                Ok(bytes)
            })
            .collect::<Answer<Vec<_>>>()?;
        Ok(self.row.seen(&levels))
    }
}

impl RtSide<'_> {
    /// [`crate::case::Side::tiled_texture`] on the runtime.
    pub(super) fn tiled_texture_run(
        &mut self,
        row: Row,
        examples: Option<Handle>,
    ) -> Answer<Vec<(&'static str, Seen)>> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        match row {
            Row::Take => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                s.write(Content::B)?;
                let first = s.read()?;
                s.write(Content::C)?;
                let after = s.read()?;
                s.did_modify_data()?;
                Ok(vec![
                    ("first-use", first),
                    ("after-a-write", after),
                    ("after-did-modify-data", s.read()?),
                ])
            }
            Row::BlitInTheFirstUse => {
                let mut s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                let command_buffer = s.command_buffer()?;
                s.encode_blit_into_the_buffer(&command_buffer, Content::B)?;
                s.encode_use(&command_buffer)?;
                s.run(&command_buffer)?;
                Ok(vec![
                    ("first-use", s.used()?),
                    ("buffer", s.held()?),
                    ("later-use", s.read()?),
                ])
            }
            Row::BlitBeforeTheFirstUse => {
                let mut s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                let blit = s.command_buffer()?;
                s.encode_blit_into_the_buffer(&blit, Content::B)?;
                blit.commit().map_err(of_rt)?;
                let first = s.read()?;
                s.completed(&blit)?;
                Ok(vec![("first-use", first), ("later-use", s.read()?)])
            }
            Row::EncodedBeforeTheCall | Row::CallBeforeTheEncoding => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                let first = s.read()?;
                let command_buffer = s.command_buffer()?;
                let encoded_first = row == Row::EncodedBeforeTheCall;
                if encoded_first {
                    s.encode_use(&command_buffer)?;
                }
                s.write(Content::C)?;
                s.did_modify_data()?;
                if !encoded_first {
                    s.encode_use(&command_buffer)?;
                }
                s.run(&command_buffer)?;
                Ok(vec![
                    ("first-use", first),
                    ("use", s.used()?),
                    ("later-use", s.read()?),
                ])
            }
            Row::WaitAfterABlit | Row::WaitBeforeABlit => {
                let mut s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                let event = on.device.new_shared_event().map_err(of_rt)?;
                let command_buffer = s.command_buffer()?;
                let wait_first = row == Row::WaitBeforeABlit;
                let wait = || command_buffer.encode_wait_for_event(event.as_event(), 1);
                if wait_first {
                    wait().map_err(of_rt)?;
                }
                s.encode_blit_into_the_buffer(&command_buffer, Content::B)?;
                if !wait_first {
                    wait().map_err(of_rt)?;
                }
                s.encode_use(&command_buffer)?;
                command_buffer.commit().map_err(of_rt)?;
                std::thread::sleep(WHILE_WAITING);
                let waiting = s.held()?;
                s.write(Content::C)?;
                event.set_signaled_value(1);
                s.completed(&command_buffer)?;
                let mut seen = vec![("buffer-while-waiting", waiting), ("first-use", s.used()?)];
                if wait_first {
                    seen.push(("buffer", s.held()?));
                }
                seen.push(("later-use", s.read()?));
                Ok(seen)
            }
            Row::BlitWrite | Row::KernelWrite | Row::RenderWrite => {
                let usage = match row {
                    Row::KernelWrite => rt::TextureUsage::SHADER_WRITE,
                    Row::RenderWrite => rt::TextureUsage::RENDER_TARGET,
                    _ => rt::TextureUsage::empty(),
                };
                let mut s = Sequence::new(on, row, usage)?;
                let first = s.read()?;
                let command_buffer = s.command_buffer()?;
                match row {
                    Row::BlitWrite => s.encode_blit_into_the_texture(&command_buffer)?,
                    Row::KernelWrite => {
                        let examples = examples.ok_or_else(|| {
                            Failure::named("NoLibrary", "the kernel row's examples library")
                        })?;
                        self.encode_kernel_write(&mut s, &command_buffer, examples)?;
                    }
                    _ => self.encode_render_write(&s, &command_buffer)?,
                }
                s.run(&command_buffer)?;
                let buffer = s.held()?;
                let written = s.read()?;
                s.did_modify_data()?;
                Ok(vec![
                    ("first-use", first),
                    ("buffer-after-the-write", buffer),
                    ("use-after-the-write", written),
                    ("use-after-did-modify-data", s.read()?),
                    ("buffer", s.held()?),
                ])
            }
            Row::GetBytesBeforeTheFirstUse => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                Ok(vec![("get-bytes", s.get_bytes()?)])
            }
            Row::GetBytesAfterTheFirstUse => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                let first = s.read()?;
                s.write(Content::B)?;
                let bytes = s.get_bytes()?;
                Ok(vec![
                    ("first-use", first),
                    ("get-bytes", bytes),
                    ("use", s.read()?),
                ])
            }
            Row::OverShared => {
                let (buffer, _block) = shared(on, LENGTH)?;
                let seen = [
                    ("managed-descriptor", rt::StorageMode::Managed),
                    ("shared-descriptor", rt::StorageMode::Shared),
                    ("private-descriptor", rt::StorageMode::Private),
                ];
                self.makes(&buffer, &seen)
            }
            Row::OverPrivate => {
                let private = rt::MemoryClass::Private;
                let block = (on.device.take_block(private, LENGTH)).map_err(of_rt)?;
                let buffer = (on.device.new_buffer(block.id, 0, LENGTH, None)).map_err(of_rt)?;
                let seen = [
                    ("managed-descriptor", rt::StorageMode::Managed),
                    ("private-descriptor", rt::StorageMode::Private),
                ];
                self.makes(&buffer, &seen)
            }
            Row::TwoLevels | Row::ThreeLevels => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                // The levels past the first are made by the device's blit filter at each take.
                (self.encoder_notes).insert(rt::BlitCommandEncoder::GENERATE_MIPMAPS_NOTE);
                s.write(Content::B)?;
                let first = s.read_levels()?;
                s.write(Content::C)?;
                let after = s.read_levels()?;
                s.did_modify_data()?;
                let called = s.read_levels()?;
                s.write(Content::A)?;
                let got = s.get_bytes_of_levels()?;
                let mut seen = Vec::new();
                for (stage, levels) in Stage::ALL.into_iter().zip([first, after, called, got]) {
                    for (level, held) in (0..).zip(levels) {
                        seen.push((stage.site(level), held));
                    }
                }
                Ok(seen)
            }
            Row::PickedIntegerLevels | Row::MeanIntegerLevels | Row::SharedExponentLevels => {
                let s = Sequence::new(on, row, rt::TextureUsage::empty())?;
                // The levels past the first are the runtime's one form for the format at each
                // take: the device's nearest blit, or zero.
                (self.encoder_notes).insert(rt::Buffer::TILED_LEVELS_NOTE);
                s.write(Content::B)?;
                let first = s.read_levels()?;
                s.write(Content::C)?;
                s.did_modify_data()?;
                let called = s.read_levels()?;
                let mut seen = Vec::new();
                for (&stage, levels) in row.stages().iter().zip([first, called]) {
                    for (level, held) in (0..).zip(levels) {
                        seen.push((stage.site(level), held));
                    }
                }
                Ok(seen)
            }
            Row::OverManagedTwoCopies | Row::OverManagedOneCopy => {
                let one = on.device.has_unified_memory();
                let lacks = match (row, one) {
                    (Row::OverManagedTwoCopies, true) => Some(TWO_COPIES),
                    (Row::OverManagedOneCopy, false) => Some(ONE_COPY),
                    _ => None,
                };
                if let Some(lacks) = lacks {
                    let mut failure = Failure::named("CopiesOfAManagedBuffer", lacks);
                    failure.lacks = Some(lacks.to_owned());
                    return Err(failure);
                }
                let bytes =
                    (on.device.take_block(rt::MemoryClass::Shared, LENGTH)).map_err(of_rt)?;
                let copy = match one {
                    true => None,
                    false => Some(
                        (on.device.take_block(rt::MemoryClass::Private, LENGTH)).map_err(of_rt)?,
                    ),
                };
                let at = |block: &rt::Block| (block.id, 0);
                let managed = (on.device)
                    .new_managed_buffer(at(&bytes), copy.as_ref().map(at), LENGTH, 0)
                    .map_err(of_rt)?;
                let seen = [
                    ("managed-descriptor", rt::StorageMode::Managed),
                    ("shared-descriptor", rt::StorageMode::Shared),
                ];
                // The blocks are given back as their handles drop, after the buffer's.
                let made = self.makes(&managed, &seen);
                drop((managed, bytes, copy));
                made
            }
        }
    }

    /// The make over `buffer` with each descriptor of `seen`'s storage modes: the texture's
    /// storage mode where it is made, nil where the runtime answers Metal's nil.
    fn makes(
        &self,
        buffer: &rt::Buffer,
        seen: &[(&'static str, rt::StorageMode)],
    ) -> Answer<Vec<(&'static str, Seen)>> {
        let on = self.on;
        let mut answers = Vec::new();
        for &(site, storage) in seen {
            let d = descriptor(PixelFormat::BGRA8Unorm, storage, rt::TextureUsage::empty());
            let index = on.texture_index(d.pixel_format, d.usage);
            let made = match buffer.new_tiled_texture(&d, index, 0, ROW) {
                Ok(texture) => Seen::Made(mode_name(texture.descriptor().storage_mode)),
                Err(rt::Error::Refused(rt::Refusal::TiledTextureNotShared { .. })) => Seen::Nil,
                Err(error) => return Err(on.failure(&error)),
            };
            answers.push((site, made));
        }
        Ok(answers)
    }

    /// Encodes into `command_buffer` `invert_texels` of `examples` from a plain texture holding
    /// [`Content::K_SOURCE`] into the sequence's texture: K over every texel.
    fn encode_kernel_write(
        &mut self,
        s: &mut Sequence<'_>,
        command_buffer: &rt::CommandBuffer,
        examples: Handle,
    ) -> Answer<()> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        let descriptor =
            rt::ComputePipelineDescriptor::new(self.kernel(examples, "invert_texels")?);
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(of_rt)?;
        let mut d = descriptor_of_source();
        d.storage_mode = rt::StorageMode::Shared;
        let index = on.texture_index(d.pixel_format, d.usage);
        let source = (on.device.new_texture(&d, index)).map_err(of_rt)?;
        let texels = Content::K_SOURCE.repeat(TEXELS / 4);
        (source.replace_region(
            WHOLE,
            0,
            0,
            texels.as_slice().into(),
            u64::from(WIDTH) * 4,
            0,
        ))
        .map_err(of_rt)?;
        let mut encoder =
            (command_buffer.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        encoder.set_texture(Some(&source), 0).map_err(of_rt)?;
        encoder.set_texture(Some(&s.texture), 1).map_err(of_rt)?;
        (encoder.dispatch_threads([WIDTH, HEIGHT, 1], [WIDTH, HEIGHT, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        s.textures.push(source);
        Ok(())
    }

    /// Encodes into `command_buffer` a render pass into the sequence's texture that clears it to
    /// [`Content::R_CLEAR`] and stores it: R over every texel.
    fn encode_render_write(
        &mut self,
        s: &Sequence<'_>,
        command_buffer: &rt::CommandBuffer,
    ) -> Answer<()> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        let mut pass = rt::RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(s.texture.clone());
        color.load_action = rt::LoadAction::Clear;
        let [red, green, blue, alpha] = Content::R_CLEAR;
        color.clear_color = rt::ClearColor {
            red,
            green,
            blue,
            alpha,
        };
        let encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        encoder.end_encoding();
        Ok(())
    }
}

/// The descriptor of the kernel row's source: a plain texture of the sequence's size and format
/// that shaders read.
fn descriptor_of_source() -> rt::TextureDescriptor {
    let format = PixelFormat::BGRA8Unorm;
    descriptor(format, rt::StorageMode::Shared, rt::TextureUsage::empty())
}

impl Sequence<'_> {
    /// Encodes into `command_buffer` a blit of G from a new Shared buffer over the whole texture.
    fn encode_blit_into_the_texture(&mut self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        let row = u64::from(WIDTH) * 4;
        let (source, block) = shared(self.on, TEXELS as u64)?;
        write(&source, &Content::G.bytes(TEXELS))?;
        self.blocks.push(block);
        let mut blit = command_buffer
            .blit_command_encoder()
            .map_err(self.of_rt())?;
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        let size = [WIDTH, HEIGHT, 1];
        let place = rt::TexturePlace::default();
        (blit.copy_from_buffer(&source, layout, size, &self.texture, place))
            .map_err(self.of_rt())?;
        blit.end_encoding();
        Ok(())
    }
}
