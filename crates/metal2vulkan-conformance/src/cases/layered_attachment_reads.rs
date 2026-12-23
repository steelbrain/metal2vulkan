//! What a draw reads through a texture bound to its fragment function where its pass renders
//! several slices, faces, planes or levels of that texture's image.
//!
//! Each row makes one image of three planes (slices of an array, faces of a cube, depth planes of
//! a 3D texture), clears each to a colour of its own in a pass of its own, then runs one pass that
//! loads two of them and draws once into one, `to`, reading one, `from`, at the fragment's own
//! pixel, and reads all three planes back. The draw covers the left half of the plane, so its right
//! half says what the load left. Metal's answer in every row is the plane the texture names, as the
//! pass loaded it, whichever plane the draw renders: a side that reads the layer the draw renders
//! answers that plane's own colour.
//!
//! | case | the pass | what the function reads through |
//! |---|---|---|
//! | `layered-read-slice-views` | two layers of one attachment (`renderTargetArrayLength` 2) | a view of one slice: a 2D view, a 2D array view, a multisample view, a cube's face, and a slice at level 1 |
//! | `layered-read-whole-images` | the same | the whole array, cube or 3D texture, the plane named by the function |
//! | `layered-read-beside-fetch` | the same | a 2D view of one slice, beside `[[color(0)]]`, which is the layer the draw renders |
//! | `attached-slices-read` | two attachments of one slice each | a 2D view, a 2D array view and a multisample view of one slice, and the whole array |
//!
//! A memoryless target is in no row: Metal allows no shader access to one through a texture, and a
//! `[[color(n)]]` read of it reads no slice but its own.
//!
//! Nothing here can fault a GPU: one triangle a pass, no loop, every plane read inside its image,
//! and no fragment reads a texel another fragment writes.

use crate::allowance::Allowance;
use crate::case::{
    call, drawn_or_refused, made, pipeline_or_refused, refused_leg, Abort, Case, Failure, Handle,
    Input, MetalSource, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape, TargetSpec,
};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::{ColorWriteMask, PixelFormat, PrimitiveTopologyClass, TextureType};

/// The fixture every function of the family lives in.
const FIXTURE: &str = "layer_reads/layer_reads";

/// The vertex function of a layered pass: the fullscreen triangle into the layer vertex buffer 0
/// names.
const VERTEX: &str = "lrd_vertex";

/// The vertex function of a pass of one layer: the same triangle, naming none.
const PLAIN_VERTEX: &str = "lrd_plain_vertex";

/// Every image's format: a cleared value of `k / 255` is read and written back as `k`.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The side of every image's level 0, in texels.
const SIDE: u32 = 8;

/// The planes a row clears and reads back; the pass renders the first two.
const PLANES: u32 = 3;

/// The layers of a layered row's pass.
const LAYERS: u32 = 2;

/// The samples of a multisampled row.
const SAMPLES: u32 = 4;

/// What a row's function reads through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Through {
    /// A 2D view of one slice of an array.
    Slice,
    /// The same at level 1 of an array of two levels.
    Level,
    /// A 2D array view of one slice of an array.
    ArrayOfOne,
    /// A multisample view of one slice of a multisample array.
    Samples,
    /// A 2D view of one face of a cube.
    Face,
    /// The whole array.
    Array,
    /// The whole cube.
    Cube,
    /// The whole 3D texture.
    Volume,
    /// A 2D view of one slice, beside `[[color(0)]]`.
    BesideFetch,
}

impl Through {
    fn name(self) -> &'static str {
        match self {
            Through::Slice => "2d-view",
            Through::Level => "2d-view-of-level-1",
            Through::ArrayOfOne => "array-view-of-one",
            Through::Samples => "multisample-view",
            Through::Face => "face-view",
            Through::Array => "whole-array",
            Through::Cube => "whole-cube",
            Through::Volume => "whole-volume",
            Through::BesideFetch => "2d-view-beside-color-0",
        }
    }

    fn fragment(self) -> &'static str {
        match self {
            Through::Slice | Through::Level | Through::Face => "lrd_plane",
            Through::ArrayOfOne | Through::Array => "lrd_array",
            Through::Samples => "lrd_samples",
            Through::Cube => "lrd_cube",
            Through::Volume => "lrd_volume",
            Through::BesideFetch => "lrd_fetch",
        }
    }

    /// The level the row clears, renders, reads and answers.
    fn level(self) -> u32 {
        u32::from(self == Through::Level)
    }

    fn extent(self) -> [u32; 2] {
        TargetShape::level_size([SIDE; 2], self.level())
    }

    fn samples(self) -> u32 {
        match self {
            Through::Samples => SAMPLES,
            _ => 1,
        }
    }

    /// The image the pass renders.
    fn target(self) -> TargetSpec {
        let shape = match self {
            Through::Samples => TargetShape::multisample_array(PLANES),
            Through::Face | Through::Cube => TargetShape {
                texture_type: TextureType::Cube,
                ..TargetShape::chain(1)
            },
            Through::Volume => TargetShape::volume(PLANES),
            Through::Level => TargetShape::array(PLANES).leveled(2),
            _ => TargetShape::array(PLANES),
        };
        TargetSpec::read(FORMAT, [SIDE; 2])
            .shaped(shape)
            .multisampled(self.samples())
    }

    /// The view of plane `plane` the function is given, None where it is given the image.
    fn view(self, plane: u32) -> Option<ViewRequest> {
        let texture_type = match self {
            Through::Slice | Through::Level | Through::Face | Through::BesideFetch => {
                TextureType::Type2D
            }
            Through::ArrayOfOne => TextureType::Type2DArray,
            Through::Samples => TextureType::Type2DMultisample,
            Through::Array | Through::Cube | Through::Volume => return None,
        };
        let shape = self.target().shape?;
        let parent = ParentShape {
            texture_type: shape.texture_type,
            format: FORMAT,
            levels: u64::from(shape.levels),
            slices: match shape.texture_type {
                TextureType::Cube => 6,
                _ => u64::from(shape.array_length),
            },
            is_a_view: false,
        };
        Some(
            ViewRequest::whole(ViewCall::LevelsSlices, &parent, FORMAT)
                .levels(u64::from(self.level()), 1)
                .slices(texture_type, u64::from(plane), 1),
        )
    }

    /// Where an attachment renders plane `plane`.
    fn place(self, plane: u32) -> AttachmentPlace {
        match self {
            Through::Volume => AttachmentPlace::plane(plane),
            _ => AttachmentPlace {
                level: self.level(),
                ..AttachmentPlace::slice(plane)
            },
        }
    }

    /// Where a blit reads plane `plane` of the image, or of what a multisampled one resolves into.
    fn read_at(self, plane: u32) -> ReadAt {
        match self {
            Through::Volume => ReadAt::depth_plane(plane),
            _ => ReadAt::new(self.level(), plane),
        }
    }
}

/// One row: what the function reads through, the plane the draw renders and the plane it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    through: Through,
    to: u32,
    from: u32,
    /// The pass renders the two planes as two attachments, `to` first, else as two layers of one.
    apart: bool,
}

impl Row {
    fn site(&self) -> String {
        format!(
            "{}/plane-{}-into-{}",
            self.through.name(),
            self.from,
            self.to
        )
    }

    fn vertex(&self) -> &'static str {
        match self.apart {
            true => PLAIN_VERTEX,
            false => VERTEX,
        }
    }

    /// The bytes the functions read: the layer the vertex function names, and the slice, face or
    /// plane of the bound texture the fragment function names.
    fn words(&self) -> [u8; 8] {
        let plane = match self.through {
            Through::Array | Through::Cube | Through::Volume => self.from,
            _ => 0,
        };
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&self.to.to_le_bytes());
        bytes[4..].copy_from_slice(&plane.to_le_bytes());
        bytes
    }

    fn colors(&self) -> Vec<Option<ColorState>> {
        let first = Some(ColorState::new(FORMAT));
        let masked = Some(ColorState::new(FORMAT).masked(ColorWriteMask::NONE));
        match self.apart {
            true => vec![first, masked],
            false => vec![first],
        }
    }

    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::of(
            StageFunction::named(self.vertex()),
            Some(StageFunction::named(self.through.fragment())),
            colors,
        )
        .multisampled(self.through.samples())
        .topology_class(PrimitiveTopologyClass::Triangle)
    }

    /// The left half of the plane, which the draw covers.
    fn drawn(&self) -> ScissorBox {
        let [width, height] = self.through.extent();
        ScissorBox::new(0, 0, u64::from(width / 2), u64::from(height))
    }

    /// The pass that draws.
    fn pass(&self, held: &Held) -> RenderPass {
        let at = |plane| PassColor::loaded(held.target).placed(self.through.place(plane));
        let colors = match self.apart {
            true => vec![at(self.to), at(self.from)],
            false => vec![at(0)],
        };
        let mut steps = vec![RenderStep::Pipeline(
            *held.pipeline.as_ref().unwrap_or(&Handle(0)),
        )];
        if !self.apart {
            steps.push(RenderStep::VertexBuffer {
                buffer: held.words,
                offset: 0,
                index: 0,
            });
        }
        steps.extend([
            RenderStep::FragmentBuffer {
                buffer: held.words,
                offset: 4,
                index: 0,
            },
            RenderStep::FragmentTexture {
                texture: held.view,
                index: 0,
            },
            RenderStep::Scissor(self.drawn()),
            RenderStep::triangle(),
        ]);
        RenderPass::clearing(colors)
            .layered(if self.apart { 0 } else { LAYERS })
            .drawing(steps)
    }

    /// The row's program: a clear a plane, the draw's pass where its pipeline was made, a resolve
    /// a plane where the image is multisampled, and a read a plane. With it, where the draw's pass
    /// is in it.
    fn program(&self, held: &Held) -> (Vec<RenderWork>, Option<usize>) {
        let mut work = Vec::new();
        for plane in 0..PLANES {
            let color = PassColor::cleared(held.target, prior(plane).map(|k| f64::from(k) / 255.0));
            work.push(RenderWork::Pass(RenderPass::clearing(vec![
                color.placed(self.through.place(plane))
            ])));
        }
        let drawn = held.pipeline.is_ok().then_some(work.len());
        if drawn.is_some() {
            work.push(RenderWork::Pass(self.pass(held)));
        }
        if let Some(resolve) = held.resolve {
            for plane in 0..PLANES {
                let place = self.through.place(plane).resolving_into(0, plane);
                let color = PassColor::loaded(held.target).resolving(resolve);
                work.push(RenderWork::Pass(RenderPass::clearing(vec![
                    color.placed(place)
                ])));
            }
        }
        let size = self.through.extent();
        for plane in 0..PLANES {
            work.push(RenderWork::ReadTexture {
                texture: held.resolve.unwrap_or(held.target),
                into: held.read,
                offset: u64::from(plane * plane_bytes(size)),
                row_pitch: 4 * size[0],
                size,
                at: self.through.read_at(plane),
                plane: Plane::Whole,
            });
        }
        (work, drawn)
    }
}

/// What a side made of a row.
struct Held {
    target: Handle,
    /// The single-sampled array a multisampled image resolves into.
    resolve: Option<Handle>,
    /// The texture the function is given: a view, or the image.
    view: Handle,
    pipeline: Result<Handle, Failure>,
    words: Handle,
    read: Handle,
}

/// The colour plane `plane` is cleared to, in the units of its format.
fn prior(plane: u32) -> [u8; 4] {
    let plane = plane as u8;
    [16 + 32 * plane, 128 + plane, 192 + plane, 255]
}

fn plane_bytes(size: [u32; 2]) -> u32 {
    4 * size[0] * size[1]
}

/// The layout a plane is read under: a row of the layout a row of texels, an element a channel.
fn layout(through: Through, plane: u32) -> ByteLayout {
    let at = through.read_at(plane);
    let [width, height] = through.extent();
    ByteLayout {
        region: Region::Texture {
            level: at.level,
            slice: at.slice,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, at.depth_plane],
            size: [width, height, 1],
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: 4 * width,
        row_pitch: 4 * width,
        rows: height,
        image_pitch: plane_bytes([width, height]),
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The single-sampled array a multisampled row resolves into.
fn resolved() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE; 2]).shaped(TargetShape::array(PLANES))
}

/// Every case of the family, in the order the report lists them.
const CASES: [LayeredAttachmentReads; 4] = [
    LayeredAttachmentReads {
        name: "layered-read-slice-views",
        through: &[
            Through::Slice,
            Through::Level,
            Through::ArrayOfOne,
            Through::Samples,
            Through::Face,
        ],
        apart: false,
    },
    LayeredAttachmentReads {
        name: "layered-read-whole-images",
        through: &[Through::Array, Through::Cube, Through::Volume],
        apart: false,
    },
    LayeredAttachmentReads {
        name: "layered-read-beside-fetch",
        through: &[Through::BesideFetch],
        apart: false,
    },
    LayeredAttachmentReads {
        name: "attached-slices-read",
        through: &[
            Through::Slice,
            Through::ArrayOfOne,
            Through::Samples,
            Through::Array,
        ],
        apart: true,
    },
];

/// One case of the family.
#[derive(Clone, Copy)]
pub struct LayeredAttachmentReads {
    name: &'static str,
    through: &'static [Through],
    apart: bool,
}

/// The cases the suite holds.
pub fn all() -> Vec<LayeredAttachmentReads> {
    CASES.to_vec()
}

impl LayeredAttachmentReads {
    /// The case's rows: each plane of the pass read into the other, and, in a layered pass, plane 1
    /// into itself, whose texels the draw's own fragments alone write.
    fn rows(&self) -> Vec<Row> {
        let pairs: &[(u32, u32)] = match self.apart {
            true => &[(1, 0), (0, 1)],
            false => &[(1, 0), (0, 1), (1, 1)],
        };
        (self.through.iter())
            .flat_map(|&through| {
                pairs.iter().map(move |&(from, to)| Row {
                    through,
                    to,
                    from,
                    apart: self.apart,
                })
            })
            .collect()
    }

    fn fixture() -> Fixture {
        Fixture {
            name: FIXTURE,
            entry: VERTEX,
        }
    }
}

impl Case for LayeredAttachmentReads {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone: every texel still compares exactly. A device whose fetches Vulkan
        // orders between draws alone announces `unordered-fetch-within-draw`, a note of the
        // overlapping fragments of one draw, and each draw here is one triangle.
        match self.through.contains(&Through::BesideFetch) {
            true => vec![crate::replay::notice_allowance(
                Degradation::UnorderedFetchWithinDraw.code(),
            )],
            false => Vec::new(),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        let mut entries = vec![if self.apart { PLAIN_VERTEX } else { VERTEX }];
        for through in self.through {
            if !entries.contains(&through.fragment()) {
                entries.push(through.fragment());
            }
        }
        for entry in entries {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(Self::fixture().text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (name, extension) in [("air", RUNTIME_TEXT), ("air-typed", METAL_TEXT)] {
            inputs.push(Input {
                name: name.to_owned(),
                digest: Digest::sha256(Self::fixture().text(extension)?.as_bytes()),
            });
        }
        for row in self.rows() {
            let site = row.site();
            let zero = Handle(0);
            let held = Held {
                target: zero,
                resolve: (row.through.samples() > 1).then_some(zero),
                view: zero,
                pipeline: Ok(zero),
                words: zero,
                read: zero,
            };
            let colors = row.colors();
            let mut bytes = row.through.target().words();
            bytes.extend(row.pipeline(&colors).words());
            bytes.extend(row.words());
            if let Some(view) = row.through.view(row.from) {
                bytes.extend(view.site().into_bytes());
            }
            for piece in row.program(&held).0 {
                match piece {
                    RenderWork::Pass(pass) => bytes.extend(pass.words()),
                    RenderWork::ReadTexture { at, size, .. } => {
                        bytes.extend(at.words());
                        bytes.extend(size.iter().flat_map(|axis| axis.to_le_bytes()));
                    }
                    _ => {}
                }
            }
            inputs.push(Input::bytes(site, &bytes));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Self::fixture().loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        for row in self.rows() {
            let site = row.site();
            let through = row.through;
            let target = made(
                sites,
                &format!("{site}/target"),
                side.target(&through.target()),
            )?;
            let resolve = match through.samples() > 1 {
                true => Some(made(
                    sites,
                    &format!("{site}/resolve"),
                    side.target(&resolved()),
                )?),
                false => None,
            };
            let view = match through.view(row.from) {
                Some(view) => made(
                    sites,
                    &format!("{site}/view"),
                    side.texture_view(target, &view),
                )?,
                None => target,
            };
            let colors = row.colors();
            let pipeline = pipeline_or_refused(
                sites,
                &format!("{site}/pipeline"),
                side.render_pipeline(library, &row.pipeline(&colors)),
            );
            let words = made(
                sites,
                &format!("{site}/buffer/words"),
                side.buffer(&row.words()),
            )?;
            let bytes = plane_bytes(through.extent());
            let read = made(
                sites,
                &format!("{site}/buffer/read-back"),
                side.zeroed_buffer((PLANES * bytes) as usize),
            )?;
            let held = Held {
                target,
                resolve,
                view,
                pipeline,
                words,
                read,
            };
            let (work, drawn) = row.program(&held);
            let outcome = call(
                sites,
                &format!("{site}/render"),
                side.render(&work),
                |outcome| outcome.status.clone(),
            )?;
            let texels = call(
                sites,
                &format!("{site}/read-back"),
                side.read_buffer(read, 0, (PLANES * bytes) as usize),
                |_| Value::Absent,
            )?;
            let mut planes = Node::branch(format!("{site}/planes"), Vec::new());
            for (plane, texels) in (0..PLANES).zip(texels.chunks(bytes as usize)) {
                planes = planes.with(Node::leaf(
                    format!("plane-{plane}"),
                    Observed::bytes(texels.to_vec(), layout(through, plane)),
                ));
            }
            let refused = refused_leg(&held.pipeline, &outcome, drawn)
                .or_else(|| (0..work.len()).find_map(|piece| outcome.refusal(piece)));
            sites.push(drawn_or_refused(planes, refused));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every function a row names is an entry of the fixture's text.
    #[test]
    fn every_row_names_a_function_of_the_fixture() {
        let text = (LayeredAttachmentReads::fixture().text(RUNTIME_TEXT)).expect("the fixture");
        for case in CASES {
            for row in case.rows() {
                for entry in [row.vertex(), row.through.fragment()] {
                    assert!(
                        text.contains(&format!("@{entry}(")),
                        "{}: {entry}",
                        row.site()
                    );
                }
            }
        }
    }

    /// No two planes of an image start with one colour in any channel but alpha, so a read of
    /// another plane than the one the texture names answers that plane's.
    #[test]
    fn every_plane_starts_with_a_colour_of_its_own() {
        for channel in 0..3 {
            let mut units: Vec<u8> = (0..PLANES).map(|plane| prior(plane)[channel]).collect();
            units.dedup();
            assert_eq!(units.len(), PLANES as usize, "channel {channel}");
        }
    }

    /// Every view a row asks for is one Metal's validation takes of the row's image, and every
    /// row's planes lie in its pass.
    #[test]
    fn every_view_fits_its_image_and_every_plane_its_pass() {
        for case in CASES {
            for row in case.rows() {
                assert!(row.to < LAYERS && row.from < LAYERS, "{}", row.site());
                assert!(!row.apart || row.to != row.from, "{}", row.site());
                let shape = row.through.target().shape.expect("a shape");
                let slices = match shape.texture_type {
                    TextureType::Cube => 6,
                    _ => u64::from(shape.array_length),
                };
                let parent = ParentShape {
                    texture_type: shape.texture_type,
                    format: FORMAT,
                    levels: u64::from(shape.levels),
                    slices,
                    is_a_view: false,
                };
                if let Some(view) = row.through.view(row.from) {
                    assert_eq!(view.is_well_formed(&parent), None, "{}", row.site());
                }
            }
        }
    }
}
