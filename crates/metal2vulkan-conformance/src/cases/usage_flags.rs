//! A texture used in a way its usage does not name: a render pass into one made without
//! `RenderTarget`, and a read of one made with `RenderTarget` alone.
//!
//! | case | what it asks |
//! |---|---|
//! | `usage-flags-renders` | a pass that clears a texture of `ShaderRead`, of `ShaderWrite` and of `PixelFormatView` usage alone and draws its left half, then a second pass that loads it and draws a corner, in `BGRA8Unorm`, `RGBA16Float` and `R32Float`; the same into a slice of a 2D array and a face of a cube of `ShaderRead` usage |
//! | `usage-flags-reads-slots` | a texture of `RenderTarget` usage alone, cleared and drawn, then read and sampled at a fragment function's texture slot and read at a kernel's, rendered again over what it held, and read again |
//! | `usage-flags-reads-handles` | the same texture sampled by a fragment function through an argument buffer, after each of the two renderings |
//! | `usage-flags-extended-slots` | such a texture of each extended-range format, `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` and `RGB10A8_2P_XR10`, read (all four channels) and sampled at a fragment function's texture slots |
//! | `usage-flags-extended-handles` | the same, sampled through an argument buffer |
//! | `resource-usage-sample` | a texture of `RenderTarget` and `ShaderRead` usage rendered and then sampled through an argument buffer, made resident by `useResource:usage:` of `MTLResourceUsageSample` alone |
//!
//! Metal's validation layer stops the passes and the reads at slots; plain Metal carries every one
//! out. The reads' targets are `BGRA8Unorm` of `ShaderRead` usage alone, the texture a layer's
//! saved picture is drawn into.
//!
//! Every channel written is 0 or 1, exact in each format, so nothing here rounds. The functions
//! are the owned fixtures `psb_reads` (`psb_read` and `psb_sample` answer a texel's channels as
//! `(b, r, g)`, opaque, and `psb_masked` with the alpha of the texel of the texture at slot 3, here
//! the same one), `fpv_swizzled_reads` (`fpv_swz_read`) and `pph_accesses`
//! (`pph_fragment`). One draw or one small dispatch at a time over 8 by 8 textures, no loop:
//! nothing here can fault a GPU.

use crate::allowance::Allowance;
use crate::case::{
    made, Abort, ArgumentSlot, Case, Failure, Handle, Input, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StepResource,
};
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites};
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, ResourceUsage, SamplerMinMagFilter, TextureType, TextureUsage,
};

use super::extended_range_targets::{fixture_inputs, program, shader_refs};
use super::pass_start_reads::{color_bytes, corners};

/// The fixtures and the functions the cases run.
pub(super) const TARGETS: &str = "psb_reads";
pub(super) const RECT: &str = "psb_rect";
pub(super) const SOLID: &str = "psb_solid";
pub(super) const READ: &str = "psb_read";
pub(super) const SAMPLE: &str = "psb_sample";
const MASKED: &str = "psb_masked";
pub(super) const KERNELS: &str = "fpv_swizzled_reads";
pub(super) const KERNEL: &str = "fpv_swz_read";
pub(super) const HANDLES: &str = "pph_accesses";
pub(super) const HANDLE_VERTEX: &str = "pph_vertex";
pub(super) const HANDLE_FRAGMENT: &str = "pph_fragment";

/// Every texture's width and height.
pub(super) const SIDE: u32 = 8;

/// The formats, and the bytes of a texel.
pub(super) const FORMATS: [(PixelFormat, u32); 3] = [
    (PixelFormat::BGRA8Unorm, 4),
    (PixelFormat::RGBA16Float, 8),
    (PixelFormat::R32Float, 4),
];

/// The extended-range formats, and the bytes of a texel's colour word.
const EXTENDED: [(PixelFormat, u32); 4] = [
    (PixelFormat::BGR10XR, 4),
    (PixelFormat::BGR10XRSRGB, 4),
    (PixelFormat::BGRA10XR, 8),
    (PixelFormat::RGB10A82PXR10, 4),
];

/// What the reads draw into, and the bytes of a texel.
const OUT: (PixelFormat, u32) = FORMATS[0];

/// The first pass's clear, the colour it draws over the left half, and the second pass's over
/// [`CORNER`]: each differs from the one below it in red, which every format holds.
const CLEAR: [f64; 4] = [0.0, 0.0, 1.0, 1.0];
const DRAWN: [f64; 4] = [1.0, 1.0, 0.0, 0.0];
const OVER: [f64; 4] = [0.0, 1.0, 0.0, 1.0];
pub(super) const LEFT: ScissorBox = ScissorBox::new(0, 0, SIDE as u64 / 2, SIDE as u64);
const CORNER: ScissorBox = ScissorBox::new(2, 0, 4, 3);
const WHOLE: ScissorBox = ScissorBox::new(0, 0, SIDE as u64, SIDE as u64);

/// A texture a render row renders into: its name, its format's place in [`FORMATS`], its usage,
/// its type and the slice.
struct Target {
    name: &'static str,
    format: usize,
    usage: TextureUsage,
    kind: TextureType,
    slice: u32,
}

/// The textures `usage-flags-renders` renders into.
fn targets() -> Vec<Target> {
    let plain = |name, format, usage| Target {
        name,
        format,
        usage,
        kind: TextureType::Type2D,
        slice: 0,
    };
    let sliced = |name, kind, slice| Target {
        name,
        format: 0,
        usage: TextureUsage::SHADER_READ,
        kind,
        slice,
    };
    let (read, write, view) = (
        TextureUsage::SHADER_READ,
        TextureUsage::SHADER_WRITE,
        TextureUsage::PIXEL_FORMAT_VIEW,
    );
    vec![
        plain("bgra8-read", 0, read),
        plain("bgra8-write", 0, write),
        plain("bgra8-view", 0, view),
        plain("rgba16f-read", 1, read),
        plain("rgba16f-write", 1, write),
        plain("rgba16f-view", 1, view),
        plain("r32f-read", 2, read),
        plain("r32f-write", 2, write),
        plain("r32f-view", 2, view),
        sliced("bgra8-read-array", TextureType::Type2DArray, 1),
        sliced("bgra8-read-cube", TextureType::Cube, 4),
    ]
}

/// A private texture of `format` and `usage`.
pub(super) fn texture(format: PixelFormat, usage: TextureUsage) -> TextureRequest<'static> {
    TextureRequest::read_2d(format.as_raw(), SIDE, SIDE)
        .private()
        .used(usage)
}

impl Target {
    fn request(&self) -> TextureRequest<'static> {
        let mut request = texture(FORMATS[self.format].0, self.usage);
        request.texture_type = self.kind;
        if self.kind == TextureType::Type2DArray {
            request.slices = 3;
        }
        request
    }
}

/// The routes of the cases that read, and the renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    Renders,
    Slots,
    Handles,
    ExtendedSlots,
    ExtendedHandles,
    SampleUsage,
}

/// One case of this module.
pub struct UsageFlags(Row);

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    [
        Row::Renders,
        Row::Slots,
        Row::Handles,
        Row::ExtendedSlots,
        Row::ExtendedHandles,
        Row::SampleUsage,
    ]
    .into_iter()
    .map(|row| Box::new(UsageFlags(row)) as Box<dyn Case>)
    .collect()
}

/// What a sampler in an argument buffer announces.
pub(super) const HANDLE_NOTICES: [Degradation; 4] = [
    Degradation::BicubicFilterArithmetic,
    Degradation::PixelSamplerScaling,
    Degradation::SwizzledOpaqueBlackBorder,
    Degradation::ArgumentPixelSamplerScaling,
];

/// The layout of a texture of `texel` bytes a texel read back whole.
fn layout(texel: u32) -> ByteLayout {
    ByteLayout::rows(
        SIDE,
        Element::U8,
        texel * SIDE,
        texel * SIDE,
        Gaps::Compared,
    )
}

/// The draw of `area` in `color` by the pipeline `solid`.
pub(super) fn paint(solid: Handle, area: ScissorBox, color: [f64; 4]) -> Vec<RenderStep> {
    vec![
        RenderStep::Pipeline(solid),
        RenderStep::VertexBytes {
            bytes: corners([SIDE; 2], area),
            index: 0,
        },
        RenderStep::FragmentBytes {
            bytes: color_bytes(color),
            index: 0,
        },
        RECT_DRAW,
    ]
}

/// The draw of `psb_rect`'s two triangles.
const RECT_DRAW: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 6,
    instances: 1,
};

/// The first pass over `slice` of `target`: cleared, its left half drawn.
pub(super) fn first(solid: Handle, target: Handle, slice: u32) -> RenderWork {
    let color = PassColor::cleared(target, CLEAR).placed(AttachmentPlace::slice(slice));
    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(paint(solid, LEFT, DRAWN)))
}

/// The second: loaded, its corner drawn.
pub(super) fn second(solid: Handle, target: Handle, slice: u32) -> RenderWork {
    let color = PassColor::loaded(target).placed(AttachmentPlace::slice(slice));
    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(paint(solid, CORNER, OVER)))
}

/// The copy of `slice` of `texture`, of `texel` bytes a texel, into `into`.
pub(super) fn copied(texture: Handle, slice: u32, texel: u32, into: Handle) -> RenderWork {
    RenderWork::ReadTexture {
        texture,
        into,
        offset: 0,
        row_pitch: texel * SIDE,
        size: [SIDE; 2],
        plane: Plane::Whole,
        at: ReadAt::new(0, slice),
    }
}

/// A pass that clears `target` and draws it whole from `source` at texture slots 0 and, for
/// `psb_masked`, 3.
pub(super) fn drawn_from(
    (pipeline, masked): (Handle, bool),
    source: Handle,
    target: Handle,
) -> RenderWork {
    let at = |index| RenderStep::FragmentTexture {
        texture: source,
        index,
    };
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::VertexBytes {
            bytes: corners([SIDE; 2], WHOLE),
            index: 0,
        },
        at(0),
    ];
    steps.extend(masked.then(|| at(3)));
    steps.push(RECT_DRAW);
    let color = PassColor::cleared(target, [0.0; 4]);
    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
}

/// The kernel's positions, one a texel, row by row.
pub(super) fn positions() -> Vec<u8> {
    (0..SIDE * SIDE)
        .flat_map(|i| [i % SIDE, i / SIDE])
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The coordinate's step a pixel of the draw through an argument buffer, in texture widths.
pub(super) fn step() -> Vec<u8> {
    [1.0 / SIDE as f32; 2]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The sampler of the draw through an argument buffer.
pub(super) fn sampler() -> SamplerSpec {
    SamplerSpec::filtered(SamplerMinMagFilter::Nearest).for_argument_buffer()
}

/// `fixture`'s library on `side`.
pub(super) fn library(
    side: &mut dyn Side,
    sites: &mut Sites,
    fixture: &'static str,
) -> Result<Handle, Abort> {
    let at = format!("library:{fixture}");
    let loaded = Fixture::new(fixture).loaded().map_err(|why| Abort {
        at: at.clone(),
        failure: Failure::named("FixtureNotRead", why),
    })?;
    made(sites, &at, side.library(&loaded.source()))
}

/// The buffers a program's results land in: each one's site, its bytes a texel and its handle.
#[derive(Default)]
pub(super) struct Results(Vec<(String, u32, Handle)>);

impl Results {
    /// The buffer of the site `at`, `texel` bytes a texel.
    pub(super) fn buffer(
        &mut self,
        side: &mut dyn Side,
        sites: &mut Sites,
        at: String,
        texel: u32,
    ) -> Result<Handle, Abort> {
        let length = (texel * SIDE * SIDE) as usize;
        let buffer = made(sites, &format!("{at}-buffer"), side.zeroed_buffer(length))?;
        self.0.push((at, texel, buffer));
        Ok(buffer)
    }

    /// Runs `work` and records what each buffer holds after it.
    pub(super) fn run(
        self,
        side: &mut dyn Side,
        sites: &mut Sites,
        name: &str,
        work: &[RenderWork],
    ) -> Result<(), Abort> {
        let outcome = made(sites, &format!("{name}-render"), side.render(work))?;
        program(sites, &format!("{name}-program"), &outcome, work);
        for (at, texel, buffer) in self.0 {
            let length = (texel * SIDE * SIDE) as usize;
            let read = side.read_buffer(buffer, 0, length);
            let bytes = made(sites, &format!("{at}-read-back"), read)?;
            sites.push(Node::leaf(at, Observed::bytes(bytes, layout(texel))));
        }
        Ok(())
    }
}

/// The colour state of one attachment of `format`.
pub(super) fn colors(format: PixelFormat) -> [Option<ColorState>; 1] {
    [Some(ColorState::new(format))]
}

/// The pipelines of `library`'s [`RECT`] and [`SOLID`], one a format of `formats`.
pub(super) fn solids(
    side: &mut dyn Side,
    sites: &mut Sites,
    library: Handle,
    formats: &[(PixelFormat, u32)],
) -> Result<Vec<Handle>, Abort> {
    let [vertex, fragment] = [RECT, SOLID];
    let mut each = Vec::new();
    for &(format, _) in formats {
        let colors = colors(format);
        let spec = RenderPipelineSpec::new(vertex, fragment, &colors);
        each.push(made(
            sites,
            &format!("pipeline:{fragment}:{format:?}"),
            side.render_pipeline(library, &spec),
        )?);
    }
    Ok(each)
}

impl UsageFlags {
    /// The usage of the textures it renders and then reads.
    fn source_usage(&self) -> TextureUsage {
        match self.0 {
            Row::SampleUsage => TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
            _ => TextureUsage::RENDER_TARGET,
        }
    }

    /// The usage it declares of a texture an argument buffer names.
    fn declared(&self) -> ResourceUsage {
        match self.0 {
            Row::SampleUsage => ResourceUsage::SAMPLE,
            _ => ResourceUsage::READ,
        }
    }

    /// The formats of the textures it renders.
    fn formats(&self) -> &'static [(PixelFormat, u32)] {
        match self.0 {
            Row::ExtendedSlots | Row::ExtendedHandles => &EXTENDED,
            _ => &FORMATS,
        }
    }

    /// The fixtures the case reads and the functions of each.
    fn fixtures(&self) -> Vec<(&'static str, Vec<&'static str>)> {
        let targets = |rest: &[&'static str]| (TARGETS, [&[RECT, SOLID][..], rest].concat());
        match self.0 {
            Row::Renders => vec![targets(&[])],
            Row::Slots => vec![targets(&[READ, SAMPLE]), (KERNELS, vec![KERNEL])],
            Row::ExtendedSlots => vec![targets(&[MASKED, SAMPLE])],
            Row::Handles | Row::ExtendedHandles | Row::SampleUsage => vec![
                targets(&[]),
                (HANDLES, vec![HANDLE_VERTEX, HANDLE_FRAGMENT]),
            ],
        }
    }

    fn renders(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = library(side, sites, TARGETS)?;
        let solid = solids(side, sites, library, self.formats())?;
        for row in targets() {
            let name = row.name;
            let texel = FORMATS[row.format].1;
            let texture = side.texture(&row.request());
            let texture = made(sites, &format!("{name}-texture"), texture)?;
            let mut results = Results::default();
            let once = results.buffer(side, sites, format!("{name}-drawn"), texel)?;
            let twice = results.buffer(side, sites, format!("{name}-loaded"), texel)?;
            let solid = solid[row.format];
            let work = [
                first(solid, texture, row.slice),
                copied(texture, row.slice, texel, once),
                second(solid, texture, row.slice),
                copied(texture, row.slice, texel, twice),
            ];
            results.run(side, sites, name, &work)?;
        }
        Ok(())
    }

    fn reads(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let targets = library(side, sites, TARGETS)?;
        let solid = solids(side, sites, targets, self.formats())?;
        let out = colors(OUT.0);
        let drawer =
            |side: &mut dyn Side, sites: &mut Sites, library, [vertex, fragment]: [&str; 2]| {
                let spec = RenderPipelineSpec::new(vertex, fragment, &out);
                let pipeline = side.render_pipeline(library, &spec);
                made(sites, &format!("pipeline:{fragment}"), pipeline)
            };
        // The functions of the row, by their sites' names.
        let (readers, kernel, handle) = match self.0 {
            Row::ExtendedSlots => {
                let read = drawer(side, sites, targets, [RECT, MASKED])?;
                let sample = drawer(side, sites, targets, [RECT, SAMPLE])?;
                let readers = vec![("read", (read, true)), ("sample", (sample, false))];
                (readers, None, None)
            }
            Row::Handles | Row::ExtendedHandles | Row::SampleUsage => {
                let handles = library(side, sites, HANDLES)?;
                let pipeline = drawer(side, sites, handles, [HANDLE_VERTEX, HANDLE_FRAGMENT])?;
                let sampler = made(sites, "sampler", side.sampler(&sampler()))?;
                let step = made(sites, "step", side.buffer(&step()))?;
                (Vec::new(), None, Some((pipeline, sampler, step)))
            }
            _ => {
                let read = drawer(side, sites, targets, [RECT, READ])?;
                let sample = drawer(side, sites, targets, [RECT, SAMPLE])?;
                let kernels = library(side, sites, KERNELS)?;
                let kernel = side.compute_pipeline(kernels, KERNEL);
                let kernel = made(sites, "pipeline:kernel", kernel)?;
                let positions = made(sites, "positions", side.buffer(&positions()))?;
                let readers = vec![("read", (read, false)), ("sample", (sample, false))];
                (readers, Some((kernel, positions)), None)
            }
        };
        for (at, &(format, _)) in self.formats().iter().enumerate() {
            let name = format!("{format:?}").to_lowercase();
            let source = side.texture(&texture(format, self.source_usage()));
            let source = made(sites, &format!("{name}-source"), source)?;
            let arguments = match handle {
                Some((_, sampler, _)) => {
                    let slots = [
                        ArgumentSlot::Texture(source),
                        ArgumentSlot::Texture(source),
                        ArgumentSlot::Sampler(sampler),
                    ];
                    let buffer = side.argument_buffer(&slots);
                    Some(made(sites, &format!("{name}-argument-buffer"), buffer)?)
                }
                None => None,
            };
            let mut results = Results::default();
            let mut work = Vec::new();
            let rounds = [
                ("first", first(solid[at], source, 0)),
                ("second", second(solid[at], source, 0)),
            ];
            for (round, pass) in rounds {
                work.push(pass);
                let mut target = |side: &mut dyn Side, sites: &mut Sites, route: &str| {
                    let at = format!("{name}-{round}-{route}");
                    let made_target = side.texture(&texture(OUT.0, TextureUsage::SHADER_READ));
                    let target = made(sites, &format!("{at}-target"), made_target)?;
                    let into = results.buffer(side, sites, at, OUT.1)?;
                    Ok::<_, Abort>((target, copied(target, 0, OUT.1, into)))
                };
                for &(route, pipeline) in &readers {
                    let (target, copy) = target(side, sites, route)?;
                    work.extend([drawn_from(pipeline, source, target), copy]);
                }
                if let Some(((pipeline, _, step), arguments)) = handle.zip(arguments) {
                    let (target, copy) = target(side, sites, "handle")?;
                    let color = PassColor::cleared(target, [0.0; 4]);
                    let steps = vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::UseResource {
                            resource: StepResource::Texture(source),
                            usage: self.declared(),
                        },
                        RenderStep::vertex_buffer(step, 0),
                        RenderStep::fragment_buffer(arguments, 0),
                        RenderStep::triangle(),
                    ];
                    let pass = RenderPass::clearing(vec![color]).drawing(steps);
                    work.extend([RenderWork::Pass(pass), copy]);
                }
                if let Some((pipeline, positions)) = kernel {
                    // Four floats a texel.
                    let at = format!("{name}-{round}-kernel");
                    let out = results.buffer(side, sites, at, 16)?;
                    work.push(RenderWork::Dispatch(Dispatch {
                        pipeline,
                        buffers: vec![(out, 0), (positions, 0)],
                        textures: vec![source],
                        grid: [SIDE * SIDE, 1, 1],
                        threads: [SIDE, 1, 1],
                    }));
                }
            }
            results.run(side, sites, &name, &work)?;
        }
        Ok(())
    }
}

impl Case for UsageFlags {
    fn name(&self) -> &'static str {
        match self.0 {
            Row::Renders => "usage-flags-renders",
            Row::Slots => "usage-flags-reads-slots",
            Row::Handles => "usage-flags-reads-handles",
            Row::ExtendedSlots => "usage-flags-extended-slots",
            Row::ExtendedHandles => "usage-flags-extended-handles",
            Row::SampleUsage => "resource-usage-sample",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        match self.0 {
            Row::Handles | Row::ExtendedHandles | Row::SampleUsage => (HANDLE_NOTICES.iter())
                .map(|kind| crate::replay::notice_allowance(kind.code()))
                .collect(),
            _ => Vec::new(),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let each = (self.fixtures().into_iter())
            .map(|(fixture, functions)| shader_refs(fixture, &functions))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(each.concat())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (fixture, _) in self.fixtures() {
            inputs.extend(fixture_inputs(fixture, fixture)?);
        }
        let (solid, target) = (Handle(0), Handle(1));
        let passes = [first(solid, target, 0), second(solid, target, 0)];
        for (at, work) in passes.iter().enumerate() {
            if let RenderWork::Pass(pass) = work {
                inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
            }
        }
        match self.0 {
            Row::Renders => inputs.extend(targets().iter().map(|row| {
                let words = [row.request().words(), row.slice.to_le_bytes().to_vec()].concat();
                Input::bytes(format!("target:{}", row.name), &words)
            })),
            _ => {
                for &(format, _) in self.formats() {
                    let source = texture(format, self.source_usage());
                    inputs.push(Input::bytes(format!("source:{format:?}"), &source.words()));
                }
                let out = texture(OUT.0, TextureUsage::SHADER_READ);
                inputs.push(Input::bytes("target", &out.words()));
            }
        }
        match self.0 {
            Row::Renders | Row::ExtendedSlots => {}
            Row::Slots => inputs.push(Input::bytes("positions", &positions())),
            Row::Handles | Row::ExtendedHandles | Row::SampleUsage => inputs.extend([
                Input::bytes("step", &step()),
                Input::bytes("sampler", &sampler().words()),
            ]),
        }
        if self.declared() != ResourceUsage::READ {
            let usage = self.declared().as_raw().to_le_bytes();
            inputs.push(Input::bytes("useResource:usage:", &usage));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match self.0 {
            Row::Renders => self.renders(side, sites),
            _ => self.reads(side, sites),
        }
    }
}
