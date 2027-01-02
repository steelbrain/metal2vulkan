//! A texture's contents saved and restored, in the runtime's own form: for a consumer that ends a
//! device and makes its textures again on a later one (a VM's suspend and resume). Metal has no
//! counterpart: Metal gives a program a Private texture's texels only through a blit of its own.
//!
//! The form is every texel's bits in the format the texture's image holds them in, never an
//! optimally tiled image's memory, whose layout is the driver's own: it says the same on every
//! device that holds the texture in the same formats, and a [`TextureContentsInfo::form`] names
//! those, so an import into a texture that differs is refused by what differs.
//!
//! The contents go in pieces ([`TextureInner::contents_pieces`]), each of whole rows, at most
//! [`staging::BAND_LEN`] bytes, decided from the texture alone, so that a save of any length holds
//! one piece at a time.
//! A piece is one submission, waited for: its bytes pass through one span of the staging regions.
//!
//! - **One sample.** `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` of each aspect of each
//!   image: the texture's own and, where its format has one, its second plane. Vulkan
//!   defines them as moving a colour's bits, whatever they mean in its format;
//!   [`Texture::export_contents`] says what a driver changes of them. A 32-bit float depth's import is
//!   the device's copy into the depth aspect ([`Texture::FLOAT_DEPTH_UPLOAD_NOTE`]).
//!   A texture held as its blocks ([`super::blocks`]) is saved as those, which a device that
//!   decodes them writes too, and its image is unpacked from them again.
//! - **Many samples.** Vulkan's copies between an image and a buffer are single-sample. A piece's
//!   texels go between the texture and an image of the runtime's own, of the piece's extent and
//!   the texture's samples and format, by `vkCmdCopyImage`. A kernel of the runtime's own fetches
//!   each sample out of that image and stores its unit; a draw of its own, shaded once a sample,
//!   writes each into it (`crate::own`): a colour's through a view of the unsigned integer format
//!   of the texel's bytes ([`TexelBytes`]), which keeps its bits, a depth's or a stencil's in the
//!   format itself. The texture needs no usage for either. The copy is between two images of one
//!   format because KosmicKrisp (Mesa 26.3.1) copies samples between two formats of one class
//!   through a buffer it lays out as of one sample.

use super::*;
use crate::copy_out::regions;
use crate::error::{TextureContentsCause, TextureContentsDiffers};
use crate::own::{sample_write, units_format, DrawKey, SampleRun};
use metal2vulkan::pipeline::{OwnKernel, SampleAspect, SampleBytes, TexelBytes};

/// The version of the form: another where the pieces' cut or order, or what a word of the form
/// names, changes.
const FORM: u32 = 1;

/// The words of the form, 32-bit and little-endian: the form's version, the pixel format, the
/// texture type, the width, the height, the depth, the levels, the slices, the samples, and the
/// `VkFormat`s of the texture's image and of its second plane (0 for none).
const WORDS: usize = 11;

/// The bytes past a multisample piece's texels in its span and block, for the parameter blocks of
/// its work: a stencil written bit by bit takes nine.
const RUNS: u64 = 9 * SampleBytes::BYTES as u64;

/// The most texel bytes of a multisample piece.
const SAMPLE_PIECE: u64 = staging::BAND_LEN - RUNS;

/// No Metal counterpart: what a texture's contents take to save, and what they are contents of
/// ([`Texture::contents_info`]).
///
/// Plain data, which the consumer keeps as it likes (across a process's end included) and builds
/// again field by field. It means the same on every device: [`Texture::import_contents`] checks it
/// against the texture it is given to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureContentsInfo {
    /// What the contents are of, in the runtime's own words: the pixel format, the type, the size,
    /// the levels, slices and samples, the Vulkan formats that hold the texels, and the version
    /// of this form.
    pub form: [u8; 64],
    /// The bytes of every piece together.
    pub len: u64,
    /// The pieces, which [`Texture::export_contents`] names from 0.
    pub pieces: u32,
    /// The longest piece's bytes, at most 4 MiB.
    pub largest_piece: u64,
}

/// One copy of a piece: a box of whole rows of one level, slice and aspect of one image.
struct Part {
    /// Of the texture's second plane, not its own image.
    plane: bool,
    /// Its samples' units, of a multisample texture.
    samples: Option<SampleAspect>,
    copy: Transfer,
    /// The level's extent, in texels.
    extent: [u32; 3],
    /// Its first byte in the piece.
    at: u64,
    /// Its first byte in the piece's staging span, a multiple of 16: of every texel block's bytes
    /// and of the 4 a depth or stencil copy's offset is a multiple of.
    staged: u64,
}

/// One piece: its copies in the order of their bytes, its bytes, and its staging span's.
#[derive(Default)]
struct Piece {
    parts: Vec<Part>,
    len: u64,
    staged: u64,
}

/// One level and slice of an image that a piece's copies reach.
struct Reached {
    plane: bool,
    placed: Placed,
    extent: [u32; 3],
    /// The texels the copies move, each aspect's counted.
    texels: u64,
}

impl Piece {
    /// Whether its span has room for `copy` too.
    fn takes(&self, copy: &Transfer) -> bool {
        self.staged.next_multiple_of(16) + copy.len() <= staging::BAND_LEN
    }

    /// Adds `copy`, of the level whose extent is `extent`.
    fn add(
        &mut self,
        (plane, samples): (bool, Option<SampleAspect>),
        copy: Transfer,
        extent: [u32; 3],
    ) {
        let (at, staged) = (self.len, self.staged.next_multiple_of(16));
        self.len += copy.len();
        self.staged = staged + copy.len();
        self.parts.push(Part {
            plane,
            samples,
            copy,
            extent,
            at,
            staged,
        });
    }

    /// The runs of its bytes: each one's offset in the piece, in the staging span, and its length.
    fn runs(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (self.parts.iter()).map(|part| {
            let len = part.copy.len() as usize;
            (part.at as usize, part.staged as usize, len)
        })
    }

    /// Each level and slice its copies reach, once.
    fn reached(&self) -> Vec<Reached> {
        let mut reached: Vec<Reached> = Vec::new();
        for part in &self.parts {
            let placed = part.copy.placed;
            let texels = texels(placed.size);
            let same = |r: &&mut Reached| {
                (r.plane, r.placed.level, r.placed.layer)
                    == (part.plane, placed.level, placed.layer)
            };
            match reached.iter_mut().find(same) {
                Some(found) => found.texels += texels,
                None => reached.push(Reached {
                    plane: part.plane,
                    placed,
                    extent: part.extent,
                    texels,
                }),
            }
        }
        reached
    }
}

fn texels(size: [u32; 3]) -> u64 {
    size.into_iter().map(u64::from).product()
}

/// The unit of a copy of `aspect` of an image of `format`, a texture of `pf`'s: a colour's texel
/// or block, a stencil's byte, a 16-bit depth's two bytes, any other depth's four (a 24-bit
/// depth's in the low bits of its word, as Vulkan copies it).
fn unit(pf: PixelFormat, format: vk::Format, aspect: vk::ImageAspectFlags) -> CopyUnit {
    use vk::ImageAspectFlags as A;
    let held: metal2vulkan::vk::Format = format.into();
    let bytes = match aspect {
        A::STENCIL => 1,
        A::DEPTH
            if matches!(
                format,
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT
            ) =>
        {
            2
        }
        A::DEPTH => 4,
        _ => held.block().map_or(1, |block| block.size),
    };
    let block = match aspect {
        A::COLOR => formats::block_extent(pf).unwrap_or([1, 1]),
        _ => [1, 1],
    };
    CopyUnit {
        aspect,
        bytes,
        block,
    }
}

/// What a sample of `unit` of an image of `format` is to the runtime's own work; `None` for a
/// colour texel of a length no unsigned integer format has.
fn sample_aspect(format: vk::Format, unit: CopyUnit) -> Option<SampleAspect> {
    use vk::ImageAspectFlags as A;
    Some(match unit.aspect {
        A::STENCIL => SampleAspect::Stencil,
        A::DEPTH => match format {
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => SampleAspect::Depth16,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => SampleAspect::Depth32,
            _ => SampleAspect::Depth24,
        },
        _ => SampleAspect::Color(TexelBytes::of(unit.bytes)?),
    })
}

/// The format the runtime's own work reads or renders the image a multisample piece of `aspect`
/// passes through in, of a texture whose image is of `format`: a colour's unsigned integers of
/// the texel's bytes, else the image's.
fn passing_view(format: vk::Format, aspect: SampleAspect) -> vk::Format {
    match aspect {
        SampleAspect::Color(texel) => units_format(texel).1,
        _ => format,
    }
}

/// The usage of the image a multisample piece passes through: out of the texture, copied into and
/// fetched from; into it, drawn into and copied from, and a depth's or a stencil's copied into
/// first where its format holds both (`Texture::import_samples`). A depth or stencil image is
/// renderable either way: RADV (Mesa 26.3.2) holds one that is not in a layout of its own on a
/// Polaris card, and its copy between the two layouts gave other samples.
fn passing_usage(aspect: SampleAspect, import: bool) -> vk::ImageUsageFlags {
    use vk::ImageUsageFlags as U;
    match (import, aspect) {
        (false, SampleAspect::Color(_)) => U::TRANSFER_DST | U::SAMPLED,
        (false, _) => U::TRANSFER_DST | U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT,
        (true, SampleAspect::Color(_)) => U::TRANSFER_SRC | U::COLOR_ATTACHMENT,
        (true, _) => U::TRANSFER_SRC | U::TRANSFER_DST | U::DEPTH_STENCIL_ATTACHMENT,
    }
}

/// The boxes of a multisample level of `size` texels whose rows are of `unit` bytes a texel, every
/// sample's: each of whole rows, or, of a level whose row is longer than a piece, of part of a
/// row, at most `most` bytes, as `[x, y, width, height]`.
fn sample_boxes(size: [u32; 2], unit: u64, most: u64) -> impl Iterator<Item = [u32; 4]> {
    let [width, height] = size;
    let across = u64::from(width).min(most / unit);
    let down = u64::from(height).min(most / (across * unit));
    let (across, down) = (across as u32, down as u32);
    (0..height).step_by(down as usize).flat_map(move |y| {
        (0..width)
            .step_by(across as usize)
            .map(move |x| [x, y, across.min(width - x), down.min(height - y)])
    })
}

impl TextureInner {
    /// Why its contents are not its own to save, or cannot take a save's; `None` where they are.
    fn contents_cause(&self) -> Option<TextureContentsCause> {
        if self.view.is_some() {
            return Some(TextureContentsCause::View);
        }
        let over = |named: &Named| named.form != Form::Tiled;
        let Some(image) = self.image_of() else {
            return Some(TextureContentsCause::OverBuffer);
        };
        if self.named.as_ref().is_some_and(over) || self.planes.is_some() {
            return Some(TextureContentsCause::OverBuffer);
        }
        if image.drawable.is_some() {
            return Some(TextureContentsCause::Drawable);
        }
        (image.surface() || image.imported.is_some()).then_some(TextureContentsCause::SurfacePlane)
    }

    /// Whether it holds nothing a save would lose, as of the work the device has run: Memoryless,
    /// a tiled texture whose next use fills it whole from its buffer, or a heap's texture whose
    /// bytes another resource's writes left undefined (`crate::alias`).
    fn holds_nothing(&self) -> bool {
        let owed = (self.named.as_ref())
            .and_then(|named| named.owed.as_ref())
            .is_some_and(|owed| owed.load(Ordering::Relaxed))
            || (self.fed.as_ref()).is_some_and(|fed| fed.owes());
        self.descriptor.storage_mode == StorageMode::Memoryless
            || owed
            || self.placement().is_some_and(|place| place.owes_move())
    }

    /// The aspects of `image`, its own or its second plane, that hold the texture's texels: of a
    /// depth or stencil held in a format of both, its own alone.
    fn contents_aspects(&self, image: &Image) -> Vec<vk::ImageAspectFlags> {
        use vk::ImageAspectFlags as A;
        let metal = formats::aspects(self.descriptor.pixel_format).map_or(A::COLOR, A::from);
        [A::COLOR, A::DEPTH, A::STENCIL]
            .into_iter()
            .filter(|aspect| (image.aspects & metal).contains(*aspect))
            .collect()
    }

    /// The format its contents are of: its image's, but of a texture held as its blocks
    /// ([`super::blocks`]) the format of those, as a device that decodes them holds it, so that a
    /// save of either is taken by the other. Of the two footprints no Vulkan format has, which every
    /// device holds as blocks, the image's.
    fn contents_format(&self) -> vk::Format {
        let own = self
            .blocks()
            .and_then(|_| formats::direct_format(self.descriptor.pixel_format));
        own.map_or(self.imaged().format, vk::Format::from)
    }

    /// The form of its contents ([`WORDS`]).
    fn contents_form(&self) -> [u8; 64] {
        let d = &self.descriptor;
        let image = self.imaged();
        let plane = image
            .plane
            .as_ref()
            .map_or(0, |plane| plane.format.as_raw());
        let words: [u32; WORDS] = [
            FORM,
            d.pixel_format.as_raw(),
            d.texture_type.as_raw(),
            d.width,
            d.height,
            d.depth,
            d.mipmap_level_count,
            slices(d),
            d.sample_count,
            self.contents_format().as_raw() as u32,
            plane as u32,
        ];
        let mut form = [0; 64];
        for (bytes, word) in form.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        form
    }

    /// The pieces of its contents, in order: level by level, slice by slice, its own image's
    /// aspects and then its second plane's. A multisample texture's are a box of one aspect each;
    /// any other's take as many copies as their span has room for.
    ///
    /// Err: [`Limit::TextureContentsSamples`] where the device makes no image its samples pass
    /// through.
    fn contents_pieces(&self) -> Result<Vec<Piece>, Error> {
        let d = &self.descriptor;
        let own = self.imaged();
        let images = [(false, Some(own)), (true, own.plane.as_ref())];
        let images: Vec<_> = (images.into_iter())
            .filter_map(|(plane, image)| Some((plane, image?)))
            .map(|(plane, image)| (plane, image, self.contents_aspects(image)))
            .collect();
        let mut pieces = vec![Piece::default()];
        for level in 0..d.mipmap_level_count {
            let extent = [d.width, d.height, d.depth].map(|e| (e >> level).max(1));
            for layer in 0..slices(d) {
                for (plane, image, aspects) in &images {
                    for &aspect in aspects {
                        let unit = match self.blocks() {
                            Some(blocks) => blocks.unit(),
                            None => unit(d.pixel_format, image.format, aspect),
                        };
                        let whole = whole_level(unit, (level, layer), extent);
                        if d.sample_count == 1 {
                            for (_, copy) in whole.bands() {
                                if pieces.last().is_none_or(|piece| !piece.takes(&copy)) {
                                    pieces.push(Piece::default());
                                }
                                let piece = pieces.last_mut().expect("one was pushed");
                                piece.add((*plane, None), copy, extent);
                            }
                            continue;
                        }
                        let aspect = self.passing_samples(image, unit)?;
                        let texel = u64::from(unit.bytes) * u64::from(d.sample_count);
                        let [width, height, _] = extent;
                        for [x, y, w, h] in sample_boxes([width, height], texel, SAMPLE_PIECE) {
                            let mut copy = whole_level(unit, (level, layer), [w, h, 1]);
                            copy.placed.origin = [x, y, 0];
                            copy.row = u64::from(w) * texel;
                            copy.bytes_per_row = copy.row;
                            copy.bytes_per_image = copy.row * copy.rows;
                            let mut piece = Piece::default();
                            piece.add((*plane, Some(aspect)), copy, extent);
                            pieces.push(piece);
                        }
                    }
                }
            }
        }
        pieces.retain(|piece| !piece.parts.is_empty());
        Ok(pieces)
    }

    /// What a sample of `unit` of its image of `format` is, where the device makes the images its
    /// samples pass through, out of the texture and into it, at the texture's samples.
    ///
    /// Err: [`Limit::TextureContentsSamples`] where it does not, and for a stencil where the
    /// driver-bug row `DriverBug::MultisampleStencilCopy` applies
    /// (`Core::has_bug`), as the copy between the two images is wrong there.
    fn passing_samples(&self, image: &Image, unit: CopyUnit) -> Result<SampleAspect, Error> {
        let sample_count = self.descriptor.sample_count;
        let refused = |counts: vk::SampleCountFlags| {
            Error::Limit(Limit::TextureContentsSamples {
                sample_count,
                counts: counts.as_raw(),
            })
        };
        let aspect = sample_aspect(image.format, unit)
            .ok_or_else(|| refused(vk::SampleCountFlags::empty()))?;
        let row = self
            .core
            .has_bug(crate::floor::DriverBug::MultisampleStencilCopy);
        if row && aspect == SampleAspect::Stencil {
            return Err(refused(vk::SampleCountFlags::empty()));
        }
        let counts = [false, true]
            .map(|import| {
                let plan = Plan::passing(image, aspect, import, sample_count);
                (plan.passing_properties(&self.core))
                    .map_or(vk::SampleCountFlags::empty(), |p| p.sample_counts)
            })
            .into_iter()
            .fold(vk::SampleCountFlags::from_raw(u32::MAX), |all, of| all & of);
        match counts.contains(vk::SampleCountFlags::from_raw(sample_count)) {
            true => Ok(aspect),
            false => Err(refused(counts)),
        }
    }

    /// Its image, own or second plane, of a piece's part.
    fn contents_image(&self, plane: bool) -> &Arc<Image> {
        let own = self.imaged();
        match plane {
            true => own.plane.as_ref().unwrap_or(own),
            false => own,
        }
    }

    /// The moves of each level and slice `piece` reaches, of every aspect, for the copies of an
    /// import or an export: from home to the copies' layout, and back. An import that writes every
    /// texel a move names moves it from undefined, as `replace_region` does
    /// ([`away_into`](Self::away_into)).
    fn contents_moves(
        &self,
        piece: &Piece,
        import: bool,
    ) -> [Vec<vk::ImageMemoryBarrier2<'static>>; 2] {
        let (layout, access) = match import {
            true => (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            false => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags2::TRANSFER_READ,
            ),
        };
        let [mut aways, mut backs] = [Vec::new(), Vec::new()];
        for reached in piece.reached() {
            let image = self.contents_image(reached.plane);
            let away = self.away_of(image, &reached.placed, layout, access);
            let aspects = u64::from(image.aspects.as_raw().count_ones());
            let whole = reached.texels == texels(reached.extent) * aspects;
            aways.push(match import && whole {
                true => away.old_layout(vk::ImageLayout::UNDEFINED),
                false => away,
            });
            backs.push(self.back_of(image, &reached.placed, layout));
        }
        [aways, backs]
    }

    /// Records the copies of `piece`, of a texture of one sample, between its images and its span
    /// of `buffer` from `offset`, between two barriers, counted: into the images for an import,
    /// else out of them, the bytes then the host's to read.
    ///
    /// # Safety
    ///
    /// `command` is recording under the work lock, outside a rendering, and its upload holds the
    /// images and the span.
    unsafe fn record_contents(
        &self,
        command: vk::CommandBuffer,
        piece: &Piece,
        (buffer, offset): (vk::Buffer, u64),
        import: bool,
    ) {
        let device = &self.core.device;
        let [away, back] = self.contents_moves(piece, import);
        let levels = self.root().descriptor.mipmap_level_count;
        let mut next = None;
        let (named, enough) = written(&back, |_| levels, &mut next);
        let memory = [match import {
            true => copied(),
            false => to_host(),
        }];
        let after = vk::DependencyInfo::default()
            .memory_barriers(&memory[usize::from(import && enough)..])
            .image_memory_barriers(named);
        // SAFETY: the caller's contract; each place a copy names is in its layout between the
        // barriers, and its bytes in the span.
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&away),
            );
            for plane in [false, true] {
                let image = self.contents_image(plane);
                let copies = (piece.parts.iter())
                    .filter(|part| part.plane == plane)
                    .map(|part| {
                        let copy = part.copy.buffer_image_copy(offset + part.staged);
                        (part.copy.unit, copy)
                    });
                if import {
                    let copies: Vec<_> = copies.map(|(_, copy)| copy).collect();
                    if !copies.is_empty() {
                        let layout = image.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                        let to = image.image;
                        device.cmd_copy_buffer_to_image(command, buffer, to, layout, &copies);
                    }
                    continue;
                }
                let copies: Vec<_> = copies
                    .flat_map(|(unit, copy)| regions(&unit, copy).as_slice().to_vec())
                    .collect();
                if !copies.is_empty() {
                    let layout = image.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    let from = image.image;
                    device.cmd_copy_image_to_buffer(command, from, layout, buffer, &copies);
                }
            }
            device.cmd_pipeline_barrier2(command, &after);
        }
        self.count_moves(&away, &back);
    }

    /// Counts the two barriers of a piece's copies, and the moves in them.
    fn count_moves(
        &self,
        away: &[vk::ImageMemoryBarrier2<'_>],
        back: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        let counters = &self.core.counters;
        counters.count(Metric::UploadBarriers);
        counters.count(Metric::UploadBarriers);
        counters.count_by(Metric::HomeMoves, home_moves(away) + home_moves(back));
    }

    /// The image a multisample `part` passes through, of the box's size and the texture's samples,
    /// at home in the general layout, and its one view: of the aspect alone for a kernel's fetch
    /// (an export), else of every aspect, as an attachment.
    ///
    /// Err: [`Limit::TextureSize`] where the device makes none so large; [`Error::Vulkan`] where
    /// it or its memory cannot be made.
    fn passing_image(
        &self,
        part: &Part,
        aspect: SampleAspect,
        import: bool,
    ) -> Result<(Arc<Image>, vk::ImageView), Error> {
        let core = &self.core;
        let held = self.contents_image(part.plane);
        let plan = Plan::passing(held, aspect, import, self.descriptor.sample_count);
        let [width, height, _] = part.copy.placed.size;
        let d = TextureDescriptor {
            texture_type: TextureType::Type2DMultisample,
            width,
            height,
            array_length: 1,
            ..self.descriptor
        };
        let shape = shape(&d)?;
        let unqueried = || Error::Vulkan {
            call: "vkGetPhysicalDeviceImageFormatProperties2",
            result: vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
        };
        let properties = plan.passing_properties(core).ok_or_else(unqueried)?;
        size_within(shape.extent, shape.layers, &properties)?;
        // SAFETY: the device is live, and its image format query makes the plan's image over the
        // shape at the texture's samples (`passing_samples`).
        let made = unsafe { make(core, &d, &shape, &plan, Bind::Pooled) };
        let (image, backing, bytes, usage, ..) = made.map_err(|unmade| unmade.error(&d))?;
        core.counters.rise(Gauge::Textures);
        let mut passing = Image {
            core: Arc::clone(core),
            image,
            backing,
            bytes,
            sampled: None,
            storage: None,
            home: vk::ImageLayout::GENERAL,
            positions: false,
            attachment_reads: false,
            shadowing: None,
            shadow: false,
            resolving: None,
            aspects: held.aspects,
            format: plan.format,
            usage,
            view_formats: plan.view_formats,
            cube: false,
            stand_ins: None,
            depth_resolved: OnceLock::new(),
            blocks: None,
            first: vk::ImageLayout::UNDEFINED,
            homed: AtomicBool::new(false),
            released: Mutex::new(None),
            waiting: AtomicBool::new(false),
            depth_zeros: AtomicU8::new(0),
            zero: None,
            imported: None,
            drawable: None,
            plane: None,
            _under: None,
        };
        let aspects = match import {
            true => held.aspects,
            false => part.copy.unit.aspect,
        };
        let components = vk::ComponentMapping::default();
        // SAFETY: the image is bound, of the format, with a usage a view takes.
        let view = unsafe {
            let range = whole(aspects);
            image_view(
                core,
                image,
                shape.view_type,
                passing_view(held.format, aspect),
                components,
                range,
                None,
            )
        }?;
        passing.sampled = Some(view);
        Ok((Arc::new(passing), view))
    }

    /// The copy of a multisample `part`'s box between its image and the image it passes through,
    /// whose box starts at its first texel, of `aspects`.
    fn passing_copy(part: &Part, aspects: vk::ImageAspectFlags, import: bool) -> vk::ImageCopy {
        let placed = part.copy.placed;
        let texture = (placed.layers(aspects), placed.offset());
        let first = Placed {
            level: 0,
            layer: 0,
            origin: [0; 3],
            ..placed
        };
        let passing = (first.layers(aspects), first.offset());
        let (src, dst) = match import {
            true => (passing, texture),
            false => (texture, passing),
        };
        vk::ImageCopy {
            src_subresource: src.0,
            src_offset: src.1,
            dst_subresource: dst.0,
            dst_offset: dst.1,
            extent: placed.extent(),
        }
    }
}

/// The copy of a whole level and slice of `extent` texels in `unit`, its bytes packed.
fn whole_level(unit: CopyUnit, (level, layer): (u32, u32), extent: [u32; 3]) -> Transfer {
    let [bw, bh] = unit.block;
    let [width, height, depth] = extent;
    let row = u64::from(width.div_ceil(bw)) * u64::from(unit.bytes);
    let rows = u64::from(height.div_ceil(bh));
    Transfer {
        unit,
        placed: Placed {
            level,
            layer,
            origin: [0; 3],
            size: extent,
        },
        row,
        rows,
        images: u64::from(depth),
        bytes_per_row: row,
        bytes_per_image: row * rows,
    }
}

/// `moves` over every slice of the levels they name.
fn every_slice(
    mut moves: Vec<vk::ImageMemoryBarrier2<'static>>,
) -> Vec<vk::ImageMemoryBarrier2<'static>> {
    for to in &mut moves {
        to.subresource_range.base_array_layer = 0;
        to.subresource_range.layer_count = vk::REMAINING_ARRAY_LAYERS;
    }
    moves
}

/// The barrier that makes what the copies wrote the host's to read.
pub(super) fn to_host() -> vk::MemoryBarrier2<'static> {
    use vk::AccessFlags2 as Access;
    use vk::PipelineStageFlags2 as Stage;
    between(
        (Stage::COPY, Access::TRANSFER_WRITE),
        (Stage::HOST, Access::HOST_READ),
    )
}

/// A memory barrier from the writes of `from` to the accesses of `to`.
fn between(
    from: (vk::PipelineStageFlags2, vk::AccessFlags2),
    to: (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)
}

impl Plan {
    /// The plan of the image a multisample piece of `aspect` passes through, of a texture whose
    /// image is `held`: of that image's own format, so that the copies between the two are of one
    /// format, with `samples`; and where the runtime's own work reads or renders it in another
    /// ([`passing_view`]), listing that one, which may alone take the image's usage. It has no
    /// view of its own.
    pub(super) fn passing(held: &Image, aspect: SampleAspect, import: bool, samples: u32) -> Plan {
        let usage = passing_usage(aspect, import);
        let view = passing_view(held.format, aspect);
        let viewed = view != held.format;
        Plan {
            format: held.format,
            usage,
            samples: vk::SampleCountFlags::from_raw(samples),
            sampled: None,
            natural: ComponentMapping::IDENTITY,
            swizzled: false,
            read: false,
            storage: false,
            alias: None,
            read_form: None,
            storage_reads: false,
            home: vk::ImageLayout::GENERAL,
            extended: viewed,
            attachment_word: None,
            own_formats: None,
            positions: false,
            attachment_reads: false,
            aspects: held.aspects,
            unit: None,
            unpacked: None,
            word: 0,
            emulation: FormatEmulation::Direct,
            class: "",
            supported: usage,
            view_formats: match viewed {
                true => vec![held.format, view],
                false => Vec::new(),
            },
            cube: false,
            resolves: false,
            linear_resolves: false,
            linear_loop: false,
            linear_samples: false,
            linear_inputs: false,
            plane_loop: false,
            plane_inputs: false,
        }
    }

    /// What the device makes of the images of a plan of [`passing`](Self::passing)'s.
    pub(super) fn passing_properties(&self, core: &Core) -> Option<vk::ImageFormatProperties> {
        let mutable = match self.extended {
            true => vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
            false => vk::ImageCreateFlags::empty(),
        };
        core.image_format_properties(&crate::facts::ImageQuery {
            format: self.format,
            ty: vk::ImageType::TYPE_2D,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: self.usage,
            flags: mutable,
            view_formats: self.view_formats.clone(),
        })
    }
}

/// The work of a multisample piece, made before anything is recorded: its part, the image it
/// passes through with its view, the block its bytes and parameters lie in beside the span, and
/// the draws' key.
struct Samples<'p> {
    part: &'p Part,
    image: Arc<Image>,
    view: vk::ImageView,
    block: Arc<Block>,
    run: SampleRun,
}

impl Samples<'_> {
    /// Where the parameter blocks start in the span and in the block.
    fn runs_at(&self) -> u64 {
        self.part.copy.len().next_multiple_of(16)
    }

    /// The copy of `len` bytes from `at`, the same place in the span as in the block.
    fn copy(&self, span: u64, at: u64, len: u64, into_span: bool) -> vk::BufferCopy {
        let block = self.block.memory.range(at).1;
        let span = span + at;
        let (src_offset, dst_offset) = match into_span {
            true => (block, span),
            false => (span, block),
        };
        vk::BufferCopy {
            src_offset,
            dst_offset,
            size: len,
        }
    }
}

impl Texture {
    /// No Metal counterpart: what the texture's contents take to save, every level, slice, cube
    /// face and sample of it, by [`Texture::export_contents`], and restore, by
    /// [`Texture::import_contents`] of a texture made again on this device or another; `None`
    /// where it holds nothing a save would lose. For a consumer that ends the device with its
    /// textures live (a VM's suspend); a program's own copies are a blit's. The call submits
    /// nothing and waits for nothing, so every refusal of the texture's own is known before a
    /// save starts.
    ///
    /// `None`, nothing to save:
    /// - a Memoryless texture;
    /// - a tiled texture ([`Buffer::new_tiled_texture`]) that owes a fill, made or announced
    ///   ([`Texture::did_modify_data`], [`Texture::replace_region`]) since its last use: its next
    ///   use takes its buffer's bytes whole;
    /// - a heap's texture placed over another resource's bytes and not yet written, or whose bytes
    ///   another resource of its heap wrote since its own last write. A read of it before its
    ///   next write is undefined in Metal too, as the two are aliases of one memory, so a save
    ///   without it loses nothing a program may rely on.
    ///
    /// The texture made again in the place of one that held nothing is told so by
    /// [`Texture::import_nothing`], and then answers `None` until it is used, as the first did.
    ///
    /// The answer is of the work the device has run: a consumer that saves asks it again once
    /// [`Device::wait_idle`] answered true.
    ///
    /// Err: [`Refusal::NoTextureContents`], naming why; [`Limit::TextureContentsSamples`] for a
    /// multisample texture whose samples the device has no image to pass through.
    pub fn contents_info(&self) -> Result<Option<TextureContentsInfo>, Error> {
        self.savable()?;
        if self.inner.holds_nothing() {
            return Ok(None);
        }
        let pieces = self.inner.contents_pieces()?;
        Ok(Some(TextureContentsInfo {
            form: self.inner.contents_form(),
            len: pieces.iter().map(|piece| piece.len).sum(),
            // At most one a row of each aspect of each level and slice, which the image format
            // query bounds far below 2^32.
            pieces: pieces.len() as u32,
            largest_piece: pieces.iter().map(|piece| piece.len).max().unwrap_or(0),
        }))
    }

    /// No Metal counterpart: writes piece `piece` of the texture's contents, of the pieces
    /// [`Texture::contents_info`] counts, into the start of `into` and answers its length. The
    /// contents are what every command buffer committed, and every [`Texture::replace_region`]
    /// made, before the call left: the call is taken with no command buffer in flight alone
    /// ([`Device::wait_idle`] answered true), and one committed during the pieces' calls is the
    /// consumer's race. A Managed texture's are its image's, the device's one copy, with the bytes
    /// `replace_region` gave it.
    ///
    /// Each call is one submission, waited for, through the device's staging regions, and keeps
    /// nothing after it, so a save of any length holds one piece at a time; the pieces go in any
    /// order. The bytes are in the runtime's own form, which [`Texture::import_contents`] alone
    /// reads: every texel's bits as its image's format holds them (a compressed format's blocks, a
    /// NaN, a signed zero and an sRGB code as they are). Counted in [`Metrics::bytes_copied`], a
    /// multisample piece in [`Metrics::sample_copies`] too.
    ///
    /// The bits are what the device's copies give, the ones [`Texture::get_bytes`] and a blit give
    /// too. RADV (Mesa 26.3.2) copies an image it compresses (DCC) as the values of its format, so
    /// there a NaN may come back as another NaN, the lowest code of a signed normalized channel as the
    /// code above it, which is the same -1, and an `RGB9E5Float` word as the one of the same colour
    /// with the larger mantissas. A shader reads the same values of either.
    ///
    /// Err: as [`Texture::contents_info`];
    /// [`Refusal::ContentsInFlight`]; [`Refusal::TextureContentsPiece`] for a piece the
    /// contents do not have, or one longer than `into`; [`Limit::MemoryAllocations`] and
    /// [`Error::Vulkan`] where the memory, an image or a pipeline of the runtime's own cannot be
    /// made, the latter with `VK_ERROR_DEVICE_LOST` where the device is lost first;
    /// [`Error::Quiesced`].
    ///
    /// [`Metrics::bytes_copied`]: crate::Metrics::bytes_copied
    /// [`Metrics::sample_copies`]: crate::Metrics::sample_copies
    pub fn export_contents(&self, piece: u32, into: &mut [u8]) -> Result<u64, Error> {
        let inner = &self.inner;
        self.contents_call()?;
        let pieces = match inner.holds_nothing() {
            true => Vec::new(),
            false => inner.contents_pieces()?,
        };
        let taken = named_piece(&pieces, piece, into.len() as u64, |len, needs| len >= needs)?;
        let core = &inner.core;
        let stage = match taken.parts[0].samples {
            None => {
                let stage = core.work.stage(core, taken.staged, true)?;
                self.contents_upload(&stage, None, |command| {
                    // SAFETY: recording under the work lock, the upload holding the images and
                    // the span.
                    unsafe {
                        if let Some(blocks) = inner.blocks() {
                            return read_out(&core.device, command, || {
                                for part in &taken.parts {
                                    let boxed = blocks.boxed(&part.copy.placed, 1);
                                    let to = boxed.packed(stage.buffer, stage.offset + part.staged);
                                    blocks.copy_out(command, &boxed, &to);
                                }
                            });
                        }
                        if let Some(place) = inner.placement() {
                            crate::alias::host_read(core, command, place);
                        }
                        let span = (stage.buffer, stage.offset);
                        inner.record_contents(command, taken, span, false);
                    }
                })?;
                stage
            }
            Some(aspect) => self.export_samples(taken, aspect)?,
        };
        let value = core.work.flush();
        let waited = core.done.wait(core, value);
        if waited.is_ok() {
            // What the copies wrote is the host's before it reads it (`crate::coherence`).
            if let Some(coherence) = &core.coherence {
                let written = stage.range(coherence.atom);
                coherence.settle(core, Point::Staging, written.as_slice());
            }
            // SAFETY: the span holds every run of the piece, the copies into it completed and
            // their writes are visible to the host, and no other call takes it while this one
            // reads it; the piece's runs lie in `into` (`named_piece`).
            unsafe { crate::readback::texels(stage.host.get().as_ptr(), into, taken.runs()) };
            core.counters.count_by(Metric::BytesStaged, taken.len);
        }
        core.work.unread(&stage);
        waited.map(|()| taken.len)
    }

    /// No Metal counterpart: writes piece `piece` of contents of `info`, whose bytes are `from`,
    /// into the texture: the bytes [`Texture::export_contents`] gave for it, of a texture of the
    /// same pixel format, type, size, levels, slices and samples, held in the same Vulkan formats,
    /// on this device or another. The usage, the storage mode and the swizzle may differ. The
    /// pieces go in any order; once each is given, the texture holds the contents saved, and what
    /// no piece gave stays as it was.
    ///
    /// The call is taken with no command buffer in flight alone, submits one upload and waits for
    /// it, and leaves nothing owed that would write over it later: a tiled texture owes no fill
    /// after it, until the next announcement. The texture's image is back in its home layout, by
    /// the copy commands [`Texture::replace_region`] records.
    ///
    /// Of a heap the order is: every resource made again; the bytes of the heap's block given
    /// back; then this call for each texture whose [`Texture::contents_info`] was some, and
    /// [`Texture::import_nothing`] for each whose it was none. A texture's making moves its image
    /// out of the undefined layout, which may write its bytes, and an import writes them, so
    /// neither may come after the bytes of a live buffer it lies under. A heap's texture is, after
    /// its import, its heap's last written, and the heap's other textures over its bytes are
    /// undefined.
    ///
    /// A 32-bit float depth's import carries [`Texture::FLOAT_DEPTH_UPLOAD_NOTE`]; a multisample
    /// 16-bit or 24-bit depth's, with the export before it, [`Texture::SAMPLE_DEPTH_COPY_NOTE`].
    ///
    /// Err: as [`Texture::export_contents`]; [`Refusal::TextureContentsDiffer`] where `info` is
    /// not of such a texture, naming what differs; [`Refusal::TextureContentsPiece`] for a piece
    /// the contents do not have, or bytes not of its length; [`Refusal::NoTextureContents`] for a
    /// Memoryless texture too.
    pub fn import_contents(
        &self,
        info: &TextureContentsInfo,
        piece: u32,
        from: HostBytes<'_>,
    ) -> Result<(), Error> {
        let inner = &self.inner;
        self.contents_call()?;
        if inner.descriptor.storage_mode == StorageMode::Memoryless {
            let cause = TextureContentsCause::Memoryless;
            return Err(Error::Refused(Refusal::NoTextureContents { cause }));
        }
        if let Some(differs) = differs(&inner.contents_form(), &info.form) {
            return Err(Error::Refused(Refusal::TextureContentsDiffer { differs }));
        }
        let pieces = inner.contents_pieces()?;
        let given = named_piece(&pieces, piece, from.len() as u64, |len, needs| len == needs)?;
        let core = &inner.core;
        let fill = |stage: &staging::Stage| {
            let host = stage.host.get().as_ptr();
            for (at, staged, len) in given.runs() {
                // SAFETY: the piece's runs lie in `from` (`named_piece`), and in the span, which
                // is this call's alone until its copies are recorded.
                unsafe { from.copy_to(at, host.add(staged), len) };
            }
            // The bytes written are the GPU's before the copies run (`crate::coherence`).
            if let Some(coherence) = &core.coherence {
                let written = stage.range(coherence.atom);
                coherence.flush(core, Point::Staging, written.as_slice());
            }
        };
        match given.parts[0].samples {
            None => {
                let stage = core.work.stage(core, given.staged, false)?;
                fill(&stage);
                match inner.blocks() {
                    Some(blocks) => self.import_blocks(blocks, &stage, given)?,
                    None => self.contents_upload(&stage, None, |command| {
                        // SAFETY: recording under the work lock, the upload holding the images and
                        // the span.
                        unsafe {
                            if let Some(place) = inner.placement() {
                                crate::alias::host_write(core, command, place);
                            }
                            let span = (stage.buffer, stage.offset);
                            inner.record_contents(command, given, span, true);
                        }
                    })?,
                }
            }
            Some(aspect) => self.import_samples(given, aspect, fill)?,
        }
        core.counters.count_by(Metric::BytesStaged, given.len);
        let value = core.work.flush();
        core.done.wait(core, value)?;
        // What it holds is not its buffer's: no fill is owed over it.
        if let Some(owed) = (inner.named.as_ref()).and_then(|named| named.owed.as_ref()) {
            owed.store(false, Ordering::Relaxed);
        }
        if let Some(fed) = &inner.fed {
            fed.set(None, true);
        }
        Ok(())
    }

    /// No Metal counterpart: the restore of a texture whose [`Texture::contents_info`] answered
    /// `None`, made again: it holds nothing, and answers `None` again until it is used. A tiled
    /// texture owes a fill from its buffer, as it does from its making, and one made with its bytes
    /// to come ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)) needs them
    /// named, as it does from its making; a heap's texture's texels
    /// are undefined until it is written, as after another resource's write over its bytes; of any
    /// other texture the call does nothing. Nothing is submitted and no byte is written.
    ///
    /// A heap's texture needs the call: the runtime sees no write in the consumer's giving a
    /// heap's bytes back, so a texture that lay under a buffer written last would answer some,
    /// texels no write defined, and a later import of them would write over the buffer.
    ///
    /// Err: as [`Texture::import_contents`]'s of the texture and of the moment:
    /// [`Refusal::NoTextureContents`] (but of a Memoryless
    /// texture, which holds nothing), [`Refusal::ContentsInFlight`].
    pub fn import_nothing(&self) -> Result<(), Error> {
        self.contents_call()?;
        if let Some(place) = self.inner.placement() {
            place.overwritten();
        }
        if let Some(fed) = &self.inner.fed {
            fed.set(None, false);
            return Ok(());
        }
        self.did_modify_data()
    }

    /// Err: [`Refusal::NoTextureContents`] where the contents are not the texture's own.
    fn savable(&self) -> Result<(), Error> {
        match self.inner.contents_cause() {
            Some(cause) => Err(Error::Refused(Refusal::NoTextureContents { cause })),
            None => Ok(()),
        }
    }

    /// The checks an export and an import share, before what the piece is.
    fn contents_call(&self) -> Result<(), Error> {
        self.savable()?;
        match self.inner.core.pool.in_flight() {
            0 => Ok(()),
            command_buffers => Err(Error::Refused(Refusal::ContentsInFlight {
                command_buffers,
            })),
        }
    }

    /// Records a piece's work with `record` into an upload that holds the texture's images, the
    /// span and a multisample piece's `samples`. The span is given up where it fails.
    fn contents_upload(
        &self,
        stage: &staging::Stage,
        samples: Option<&Samples<'_>>,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<(), Error> {
        let core = &self.inner.core;
        let own = Held::Texture(Arc::clone(self.inner.imaged()));
        let plane = Held::Texture(Arc::clone(self.inner.contents_image(true)));
        let record = |_: &ash::Device, command| record(command);
        match samples {
            None => (core.work).upload(core, Some(stage), [own, plane], record),
            Some(samples) => {
                let image = Held::Texture(Arc::clone(&samples.image));
                let block = Held::Block(Arc::clone(&samples.block));
                (core.work).upload(core, Some(stage), [own, plane, image, block], record)
            }
        }
    }

    /// Records the import of `piece`, filled into the span `stage`, into the texture's `blocks`,
    /// and its image's unpack from them.
    fn import_blocks(
        &self,
        blocks: &Blocks,
        stage: &staging::Stage,
        piece: &Piece,
    ) -> Result<(), Error> {
        let inner = &self.inner;
        let core = &inner.core;
        let image = inner.imaged();
        let ready = blocks.ready()?;
        let parts: Vec<_> = (piece.parts.iter())
            .map(|part| (blocks.boxed(&part.copy.placed, 1), part.staged))
            .collect();
        let into: Vec<_> = parts.iter().map(|&(boxed, _)| boxed).collect();
        let held = (Arc::clone(image), blocks.passing(&into)?);
        let into = (&into[..], inner.placement().map(|place| &**place));
        (core.work).blocks(core, stage, held, into, |command, unpacks| {
            for (boxed, staged) in parts {
                let from = boxed.packed(stage.buffer, stage.offset + staged);
                // SAFETY: recording under the work lock, the upload holding the image and the
                // span, where the piece's blocks lie packed; no two parts are of one block, and
                // `unpacks` is the upload's, and meets none of them; what read or wrote these
                // blocks before is behind its own barrier, or completed (`super::blocks`).
                unsafe { blocks.copy_in(command, (image, ready), boxed, &from, unpacks) }
            }
        })
    }

    /// What a multisample `piece` of `aspect` needs, made: its image, and the block its bytes and
    /// parameter blocks lie in.
    fn samples<'p>(
        &self,
        piece: &'p Piece,
        aspect: SampleAspect,
        import: bool,
    ) -> Result<Samples<'p>, Error> {
        let inner = &self.inner;
        let core = &inner.core;
        let part = &piece.parts[0];
        let (image, view) = inner.passing_image(part, aspect, import)?;
        let len = part.copy.len().next_multiple_of(16) + RUNS;
        let memory = core.take_memory(MemoryClass::Private, len, Site::PrivateTake)?;
        let block = Arc::new(Block::new(memory, Arc::clone(core)));
        let [width, height, _] = part.copy.placed.size;
        Ok(Samples {
            part,
            image,
            view,
            run: SampleRun {
                address: block.memory.address,
                // A piece's row is at most its bytes, 4 MiB.
                row: part.copy.row as u32,
                origin: [0; 2],
                size: [width, height],
                samples: inner.descriptor.sample_count,
                element: 0,
                slice: 0,
                bit: 8,
            },
            block,
        })
    }

    /// Records and stages the export of a multisample `piece` of `aspect` (the module docs); the
    /// span holds its bytes once the upload completed.
    fn export_samples(&self, piece: &Piece, aspect: SampleAspect) -> Result<staging::Stage, Error> {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        let inner = &self.inner;
        let core = &inner.core;
        let kernel = OwnKernel::SamplesToBytes {
            aspect,
            arrayed: false,
        };
        let mut reads = core.own.reads(core)?;
        let pipeline = reads.pipeline(core, kernel)?;
        let samples = self.samples(piece, aspect, false)?;
        // SAFETY: the call before this one that used the set waited for its work, or found the
        // device lost, whose work Vulkan counts complete; the upload holds the image, whose view
        // it is.
        unsafe { reads.hold(core, samples.view) };
        let (runs_at, len) = (samples.runs_at(), piece.len);
        let stage = core.work.stage(core, runs_at + RUNS, true)?;
        self.write_runs(&samples, &stage, &[samples.run]);
        let [away, back] = inner.contents_moves(piece, false);
        let units = samples.run.size[0] * samples.run.samples;
        let aspects = piece.parts[0].copy.unit.aspect;
        self.contents_upload(&stage, Some(&samples), |command| {
            let device = &core.device;
            let copied = (Stage::COPY, Access::TRANSFER_WRITE);
            let read = [
                between(copied, (Stage::COMPUTE_SHADER, Access::SHADER_SAMPLED_READ)),
                between(copied, (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_READ)),
            ];
            let stored = [between(
                (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE),
                (Stage::COPY, Access::TRANSFER_READ),
            )];
            let host = [to_host()];
            let image = inner.contents_image(samples.part.plane);
            let (buffer, _) = samples.block.memory.range(0);
            let runs = [samples.copy(stage.offset, runs_at, RUNS, false)];
            let bytes = [samples.copy(stage.offset, 0, len, true)];
            let push = (samples.run.address + runs_at).to_le_bytes();
            // SAFETY: recording under the work lock, outside a rendering, the upload holding the
            // texture's images, the image its samples pass through (at home in the general layout
            // before these commands), the block and the span; the box lies in both images, the
            // bytes and the parameter blocks in the block and in the span; the kernel is of the
            // reads' layout, whose set names the image's view and whose push range holds the one
            // address.
            unsafe {
                if let Some(place) = inner.placement() {
                    crate::alias::host_read(core, command, place);
                }
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&away),
                );
                device.cmd_copy_buffer(command, stage.buffer, buffer, &runs);
                device.cmd_copy_image(
                    command,
                    image.image,
                    image.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                    samples.image.image,
                    vk::ImageLayout::GENERAL,
                    &[TextureInner::passing_copy(samples.part, aspects, false)],
                );
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&read)
                        .image_memory_barriers(&back),
                );
                let point = vk::PipelineBindPoint::COMPUTE;
                device.cmd_bind_pipeline(command, point, pipeline);
                let set = [reads.set];
                device.cmd_bind_descriptor_sets(command, point, reads.layout, 1, &set, &[]);
                let stages = vk::ShaderStageFlags::COMPUTE;
                device.cmd_push_constants(command, reads.layout, stages, 0, &push);
                let groups = units.div_ceil(SampleBytes::WORKGROUP);
                device.cmd_dispatch(command, groups, samples.run.size[1], 1);
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&stored),
                );
                device.cmd_copy_buffer(command, buffer, stage.buffer, &bytes);
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&host),
                );
            }
        })?;
        inner.count_moves(&away, &back);
        core.counters.count(Metric::UploadBarriers);
        core.counters.count(Metric::UploadBarriers);
        core.counters.count(Metric::SampleCopies);
        // The set is the next call's once this one's work completed, which the caller waits for
        // too.
        let value = core.work.flush();
        let _lost = core.done.wait(core, value);
        Ok(stage)
    }

    /// Records the import of a multisample `piece` of `aspect` (the module docs), its bytes
    /// written into its span by `fill`.
    fn import_samples(
        &self,
        piece: &Piece,
        aspect: SampleAspect,
        fill: impl FnOnce(&staging::Stage),
    ) -> Result<(), Error> {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        let inner = &self.inner;
        let core = &inner.core;
        let held = inner.contents_image(piece.parts[0].plane);
        let key = DrawKey {
            write: sample_write(core, aspect),
            format: passing_view(held.format, aspect),
            samples: vk::SampleCountFlags::from_raw(inner.descriptor.sample_count),
        };
        let pipeline = core.own.draw(core, key)?;
        let samples = self.samples(piece, aspect, true)?;
        let runs_at = samples.runs_at();
        let stage = core.work.stage(core, runs_at + RUNS, false)?;
        let draws = key.draws();
        let runs: Vec<SampleRun> = (draws.iter())
            .map(|&(bit, ..)| SampleRun { bit, ..samples.run })
            .collect();
        self.write_runs(&samples, &stage, &runs);
        fill(&stage);
        let [away, back] = inner.contents_moves(piece, true);
        // Every slice of a depth goes to the copies' source and back before one is written. ANV's
        // resolve of a cleared slice of 16 samples (Mesa 26.2.6) writes on into the next one's
        // first rows at some heights, at the slice's first use as a source: after this piece, a
        // slice's clear would land in the slice after it, imported already. All moved here, every
        // clear is written before the first texel is.
        let depth = held.aspects.contains(vk::ImageAspectFlags::DEPTH);
        let sourced = depth.then(|| inner.contents_moves(piece, false).map(every_slice));
        // A format of depth and stencil both: the image takes the box's texels between those, and
        // the copy back moves both aspects, so the one not given returns as it was. llvmpipe's
        // copy of one aspect between two such images moves both.
        let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let packed = held.aspects == both;
        self.contents_upload(&stage, Some(&samples), |command| {
            let device = &core.device;
            let attached = match aspect {
                SampleAspect::Color(_) => (
                    Stage::COLOR_ATTACHMENT_OUTPUT,
                    Access::COLOR_ATTACHMENT_WRITE,
                ),
                _ => (
                    Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                    Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            };
            let read = [between(
                (Stage::COPY, Access::TRANSFER_WRITE),
                (Stage::FRAGMENT_SHADER, Access::SHADER_STORAGE_READ),
            )];
            let taken = [
                between((Stage::COPY, Access::TRANSFER_WRITE), attached),
                between(
                    (Stage::COPY, Access::TRANSFER_WRITE),
                    (attached.0, Access::DEPTH_STENCIL_ATTACHMENT_READ),
                ),
            ];
            let drawn = [between(attached, (Stage::COPY, Access::TRANSFER_READ))];
            let (buffer, _) = samples.block.memory.range(0);
            let whole = [samples.copy(stage.offset, 0, runs_at + RUNS, false)];
            let [width, height] = samples.run.size;
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D { width, height },
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            // The draws write every sample of the one aspect copied on; nothing else is kept.
            let target = [vk::RenderingAttachmentInfo::default()
                .image_view(samples.view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1);
            let info = match aspect {
                SampleAspect::Color(_) => info.color_attachments(&target),
                SampleAspect::Stencil => info.stencil_attachment(&target[0]),
                _ => info.depth_attachment(&target[0]),
            };
            let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
            // SAFETY: as in `export_samples`; the pipeline is the device's own draw, made for the
            // attachment's format and samples, of the device's layout, whose push range holds the
            // one address; the render area is the image's.
            unsafe {
                if let Some(place) = inner.placement() {
                    crate::alias::host_write(core, command, place);
                }
                device.cmd_copy_buffer(command, stage.buffer, buffer, &whole);
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().memory_barriers(&read),
                );
                if let Some([away, back]) = &sourced {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().image_memory_barriers(away),
                    );
                    if packed {
                        device.cmd_copy_image(
                            command,
                            held.image,
                            held.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                            samples.image.image,
                            vk::ImageLayout::GENERAL,
                            &[TextureInner::passing_copy(samples.part, both, false)],
                        );
                    }
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&taken)
                            .image_memory_barriers(back),
                    );
                }
                device.cmd_begin_rendering(command, &info);
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_set_viewport(command, 0, &[viewport]);
                device.cmd_set_scissor(command, 0, &[area]);
                for (index, &(_, reference, mask)) in draws.iter().enumerate() {
                    if aspect == SampleAspect::Stencil {
                        device.cmd_set_stencil_reference(command, faces, reference);
                        device.cmd_set_stencil_write_mask(command, faces, mask);
                    }
                    let run = runs_at + index as u64 * u64::from(SampleBytes::BYTES);
                    let push = (samples.run.address + run).to_le_bytes();
                    let stages = crate::pipeline::PUSH_STAGES;
                    device.cmd_push_constants(command, core.layout, stages, 0, &push);
                    device.cmd_draw(command, 3, 1, 0, 0);
                }
                device.cmd_end_rendering(command);
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&drawn)
                        .image_memory_barriers(&away),
                );
                device.cmd_copy_image(
                    command,
                    samples.image.image,
                    vk::ImageLayout::GENERAL,
                    held.image,
                    held.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                    &[TextureInner::passing_copy(samples.part, held.aspects, true)],
                );
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&back),
                );
            }
        })?;
        inner.count_moves(&away, &back);
        if let Some([away, back]) = &sourced {
            inner.count_moves(away, back);
        }
        core.counters.count(Metric::UploadBarriers);
        for _ in 1..draws.len() {
            core.counters.count(Metric::StencilBitDraws);
        }
        core.counters.count(Metric::SampleCopies);
        Ok(())
    }

    /// Writes `runs`, a multisample piece's parameter blocks, into its span past its texels.
    fn write_runs(&self, samples: &Samples<'_>, stage: &staging::Stage, runs: &[SampleRun]) {
        let core = &self.inner.core;
        let blocks: Vec<u8> = runs.iter().flat_map(SampleRun::block).collect();
        let bytes = HostBytes::from(&blocks[..]);
        // SAFETY: the span is of the texels and nine blocks, this call's alone until its copies
        // are recorded.
        unsafe {
            let to = (stage.host.get().as_ptr()).add(samples.runs_at() as usize);
            bytes.copy_to(0, to, blocks.len());
        }
        if let Some(coherence) = &core.coherence {
            let written = stage.range(coherence.atom);
            coherence.flush(core, Point::Staging, written.as_slice());
        }
    }
}

/// Piece `piece` of `pieces`, where `fits` takes the caller's `len` bytes for the bytes it needs.
///
/// Err: [`Refusal::TextureContentsPiece`].
fn named_piece(
    pieces: &[Piece],
    piece: u32,
    len: u64,
    fits: impl FnOnce(u64, u64) -> bool,
) -> Result<&Piece, Error> {
    let named = pieces.get(piece as usize);
    let needs = named.map(|piece| piece.len);
    match named {
        Some(named) if fits(len, named.len) => Ok(named),
        _ => Err(Error::Refused(Refusal::TextureContentsPiece {
            piece,
            len,
            needs,
        })),
    }
}

/// What contents of the form `given` are of that a texture of the form `own` is not.
fn differs(own: &[u8; 64], given: &[u8; 64]) -> Option<TextureContentsDiffers> {
    use TextureContentsDiffers as Differs;
    let word =
        (own.as_chunks::<4>().0.iter().zip(given.as_chunks::<4>().0)).position(|(a, b)| a != b)?;
    Some(match word {
        1 => Differs::PixelFormat,
        2 => Differs::TextureType,
        3..=5 => Differs::Size,
        6 => Differs::Levels,
        7 => Differs::Slices,
        8 => Differs::Samples,
        9 | 10 => Differs::Held,
        _ => Differs::Form,
    })
}
